"""Admission identity must be built from real decoded packets, not mock-only fields."""
from types import SimpleNamespace

import numpy as np
import pytest
from lerobot.scripts import pi05_vla_server as api
from lerobot.scripts.pi05_backend import prepared_input_identity
from lerobot.scripts.pi05_backend import Pi05Backend
from test_pi05_backend import Prepared
from unittest.mock import Mock
from test_pi05_image_table import inputs


@pytest.mark.parametrize('flat',[False,True])
@pytest.mark.parametrize('explicit_times',[False,True])
def test_decoded_observation_preserves_reference_time_for_admission(flat,explicit_times):
    legacy,table,_=inputs()
    values=dict(table if flat else legacy)
    values['capture_finished_ns']=np.int64(999)
    if explicit_times:
        values['base_capture_ns']=np.int64(120)
        values['wrist_capture_ns']=np.int64(141)
    else:
        values.pop('base_capture_ns',None);values.pop('wrist_capture_ns',None)
    packet=api.decode_observation_packet(b'',prepared_values=values)
    assert not hasattr(packet,'base_capture_ns')
    selected=SimpleNamespace(packet=packet,error=None,version=12)
    identity=prepared_input_identity(selected)
    assert identity['source_reference_ns']==(130 if explicit_times else 999)
    assert identity['source_step']==packet.sim_step
    assert identity['control_epoch']==packet.control_epoch
    assert identity['version']==12


@pytest.mark.parametrize('flat',[False,True])
def test_prepared_identity_rejects_unknown_reference_time(flat):
    legacy,table,_=inputs()
    values=dict(table if flat else legacy)
    for name in ('capture_finished_ns','base_capture_ns','wrist_capture_ns'):
        values.pop(name,None)
    packet=api.decode_observation_packet(b'',prepared_values=values)
    assert packet.source_reference_ns < 0
    with pytest.raises(ValueError,match='source reference timestamp'):
        prepared_input_identity(SimpleNamespace(packet=packet,error=None,version=12))


def test_prepare_defers_pixel_decode_but_keeps_exact_image_window(monkeypatch):
    _,table,_=inputs()
    engine=SimpleNamespace(validate_input=Mock(),submit=Mock(return_value=True))
    backend=Pi05Backend(engine,api)
    decode=api._decode_jpeg_window
    monkeypatch.setattr(api,'_decode_jpeg_window',Mock(side_effect=AssertionError('Eager pixel decode')))
    backend.prepare(Prepared(table))
    prepared=engine.submit.call_args.args[0]
    assert prepared.decoded_images is None and prepared.base_rgb is None
    assert prepared.wrist_rgb is None
    monkeypatch.setattr(api,'_decode_jpeg_window',decode)
    expected=api.decode_observation_packet(b'',prepared_values=table,decode_window=True)
    lazy=decode(((prepared.base_jpeg,'base'),(prepared.wrist_jpeg,'wrist')),writable=False)
    np.testing.assert_array_equal(lazy[0],expected.base_rgb)
    np.testing.assert_array_equal(lazy[1],expected.wrist_rgb)
