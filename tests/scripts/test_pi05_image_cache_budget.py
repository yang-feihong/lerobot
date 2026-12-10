import numpy as np
import torch

from lerobot.scripts.pi05_image_inputs import ImageTensorCache


def cache(budget=None):
    return ImageTensorCache(('base',),1,(224,224),torch.device('cpu'),None,None,
                            max_cache_bytes=budget)


def test_cpu_cache_not_artificially_limited_to_64_entries():
    value=cache()
    assert value.capacity>150 and value.max_cache_bytes==128*1024*1024
    frame=torch.zeros(3,224,224)
    for index in range(160):value._remember('base',bytes(index.to_bytes(4,'little')),(frame.shape,frame))
    assert len(value.cache)==160
    assert value.cache_bytes<=value.max_cache_bytes


def test_budget_counts_encoded_keys_and_resets_accounting():
    value=cache(2*3*224*224*4)
    frame=torch.zeros(3,224,224)
    for index in range(4):
        value._remember('base',bytes([index])*100,(frame.shape,frame))
        assert value.cache_bytes==sum(len(key[1])+item[1].numel()*item[1].element_size()
                                      for key,item in value.cache.items())
        assert value.cache_bytes<=value.max_cache_bytes
    assert len(value.cache)==1
    value._remember('base',bytes([3])*100,(frame.shape,frame))
    assert len(value.cache)==1
    value.clear()
    assert not value.cache and value.cache_bytes==0
