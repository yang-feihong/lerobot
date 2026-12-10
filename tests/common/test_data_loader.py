import fcntl
import multiprocessing
import pytest

from lerobot.common.data_loader import training_worker_context


@pytest.mark.parametrize('device,workers,expected', [('cuda',4,'spawn'),('cuda',0,None),('cpu',4,None),('cpu',0,None)])
def test_context(device, workers, expected):
    assert training_worker_context(device, workers) == expected


def _hold_worker(connection):
    connection.send('ready')
    connection.recv()


@pytest.mark.parametrize('legacy_fork', [False, True])
def test_worker_resource_inheritance(tmp_path, legacy_fork):
    context = multiprocessing.get_context('fork' if legacy_fork else training_worker_context('cuda', 1))
    parent, child = context.Pipe()
    path = tmp_path / 'writer.lock'
    with path.open('w') as stream:
        fcntl.flock(stream, fcntl.LOCK_EX)
        worker = context.Process(target=_hold_worker, args=(child,))
        worker.start()
        assert parent.poll(15)
        assert parent.recv() == 'ready'
    try:
        with path.open('w') as stream:
            # Closing the trainer's handle must release the lock even while
            # its CPU data worker is alive.
            if legacy_fork:
                with pytest.raises(BlockingIOError):
                    fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
            else:
                fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        assert worker.is_alive()
    finally:
        parent.send('exit')
        worker.join(timeout=10)
        if worker.is_alive():
            worker.terminate()
            worker.join(timeout=5)
    assert worker.exitcode == 0
