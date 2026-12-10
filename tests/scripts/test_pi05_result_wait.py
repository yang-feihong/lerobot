from threading import Condition, Event, Thread, get_ident
from types import SimpleNamespace

from lerobot.scripts.pi05_vla_server import AsyncRTCPolicy


def engine():
    value = AsyncRTCPolicy.__new__(AsyncRTCPolicy)
    value._records_lock = Condition()
    value._records = {}
    value._latest_record = None
    value._inference_count = 0
    value._stop = Event()
    value._control_epoch = 7
    value._mailbox_condition = Condition()
    value._mailbox = None
    value._mailbox_version = 0
    value.stop_on_model_task_complete = False
    value._result_pipeline = SimpleNamespace(reset=lambda:None)
    value._input_pipeline = SimpleNamespace(reset=lambda:None,submit=lambda packet:None)
    value.recorder = SimpleNamespace(action=lambda _: None,observation=lambda _:None)
    return value


def test_result_notification_has_no_lost_wakeup():
    policy = engine()
    record = SimpleNamespace(sequence=3, control_epoch=7)
    received = []
    thread = Thread(target=lambda: received.append(policy.latest_after(2, 20)))
    thread.start()
    policy._publish_record(record)
    thread.join(1)
    assert received == [record]
    assert policy.latest_after(2, 20) is record
    assert policy.latest_after(3, 1) is None


def test_wait_releases_records_lock_and_stop_wakes_waiter():
    policy = engine()
    entered = Event()
    original = policy._records_lock.wait_for

    def waiting(*args, **kwargs):
        entered.set()
        return original(*args, **kwargs)

    policy._records_lock.wait_for = waiting
    result = []
    thread = Thread(target=lambda: result.append(policy.latest_after(0, 1000)))
    thread.start()
    assert entered.wait(1)
    with policy._records_lock:
        policy._stop.set()
        policy._records_lock.notify_all()
    thread.join(1)
    assert result == [None]


def new_epoch_packet():
    return SimpleNamespace(control_epoch=8,sim_step=0,active_sequence=-1,active_index=0)


def test_epoch_switch_clears_results_before_new_session_can_poll():
    policy=engine()
    policy._publish_record(SimpleNamespace(sequence=3,control_epoch=7))
    policy.submit(new_epoch_packet(),enqueue=False)
    assert policy.latest_after(0) is None
    assert policy.next_after(0) is None
    assert not policy._records


def test_old_publication_waiting_for_record_lock_cannot_cross_epoch_switch():
    policy=engine()
    condition=policy._records_lock
    waiting=Event();owner=get_ident()
    class Gate:
        def __enter__(self):
            if get_ident()!=owner:waiting.set()
            return condition.__enter__()
        def __exit__(self,*args):return condition.__exit__(*args)
        def notify_all(self):condition.notify_all()
    policy._records_lock=Gate()
    record=SimpleNamespace(sequence=3,control_epoch=7)
    with condition:
        publisher=Thread(target=policy._publish_record,args=(record,))
        publisher.start()
        assert waiting.wait(1)
        policy.submit(new_epoch_packet(),enqueue=False)
    publisher.join(1)
    assert not publisher.is_alive()
    assert policy._latest_record is None and not policy._records
    assert policy._inference_count==0


def test_new_goal_cannot_inherit_executed_completion_from_previous_epoch():
    import torch
    policy=engine()
    policy.stop_on_model_task_complete=True
    policy._records[3]=SimpleNamespace(sequence=3,control_epoch=7,
        action_names=('task_complete',),processed=torch.ones(1,1))
    packet=new_epoch_packet();packet.active_sequence=3;packet.active_index=1
    policy.submit(packet,enqueue=False)
    assert policy._task_complete_latched is False
