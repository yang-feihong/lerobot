from threading import Event, Thread

from lerobot.scripts.pi05_vla_server import InferenceBusyError
from test_engine_output_pipeline import engine, packet, wait_calls


def run_request(p, source, results, errors):
    try:
        results.append(p.infer_request(source))
    except BaseException as exc:
        errors.append(exc)


def test_direct_request_preparation_never_holds_model_lock():
    entered, release, first_ready = Event(), Event(), Event()
    results = []
    errors = []
    p = engine()
    make_batch = p._make_batch

    def batch(source):
        if source.sim_step == 2:
            entered.set()
            assert release.wait(3)
        return make_batch(source)

    p._make_batch = batch
    prepare = p._input_pipeline.prepare

    def prepared(source):
        value = prepare(source)
        if source.sim_step == 1:
            first_ready.set()
        return value

    p._input_pipeline.prepare = prepared
    # Hold the model until input 1 is ready and request 2 is preparing.
    p._model_lock.acquire()
    t = Thread(target=run_request, args=(p, packet(2), results, errors))
    try:
        p.submit(packet(1))
        assert first_ready.wait(2)
        t.start()
        assert entered.wait(2)
        p._model_lock.release()
        wait_calls(p, 1)
        assert p.calls[0][0] == 1 and not results and not errors
        release.set()
        t.join(2)
        assert not t.is_alive() and not errors and results[0].source_step == 2
    finally:
        if p._model_lock.locked():
            p._model_lock.release()
        release.set()
        t.join(2)
        p.stop()


def test_direct_request_prepared_before_model_switch_is_rejected_not_reinterpreted():
    prepared, release = Event(), Event()
    results = []
    errors = []
    p = engine()
    prepare = p._prepare_input

    def captured(source):
        value = prepare(source)
        prepared.set()
        assert release.wait(3)
        return value

    p._prepare_input = captured
    p._model_lock.acquire()
    t = Thread(target=run_request, args=(p, packet(1), results, errors))
    t.start()
    try:
        assert prepared.wait(2)
        with p._preparation_lock:
            p._reset_runtime_after_model_switch()
        release.set()
        p._model_lock.release()
        t.join(2)
        assert not t.is_alive() and not results and not p.calls
        assert len(errors) == 1 and isinstance(errors[0], InferenceBusyError)
        assert "switched" in str(errors[0]) and not p._request_gate.locked()
    finally:
        if p._model_lock.locked():
            p._model_lock.release()
        release.set()
        t.join(2)
        p.stop()


def test_direct_request_stopped_during_postprocess_never_returns_a_stale_result():
    entered, release = Event(), Event()
    results = []
    errors = []

    def finish(actions):
        entered.set()
        assert release.wait(3)
        return actions

    p = engine(postprocessor=finish)
    t = Thread(target=run_request, args=(p, packet(1), results, errors))
    t.start()
    try:
        assert entered.wait(2)
        p._stop.set()
        release.set()
        t.join(2)
        assert not t.is_alive() and not results and not p._records
        assert len(errors) == 1 and isinstance(errors[0], InferenceBusyError)
        assert "invalidated" in str(errors[0]) and len(p.calls) == 1
    finally:
        release.set()
        t.join(2)
        p.stop()
