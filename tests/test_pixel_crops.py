import json
import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import numpy as np
from PIL import Image

from data.make_pixel_crops import crop_object, usable_box


class ObjectCropTests(unittest.TestCase):
    def test_rejects_tiny_and_extreme_boxes_that_pull_in_unrelated_content(self):
        self.assertFalse(usable_box((0,1,0,.4)))
        self.assertFalse(usable_box((0,.1,0,.1)))
        self.assertTrue(usable_box((.1,.6,.2,.8)))

    def test_uses_off_center_object_instead_of_image_center(self):
        pixels=np.zeros((100,200,3),dtype=np.uint8)
        pixels[30:70,10:50]=[0,255,0]
        result=crop_object(Image.fromarray(pixels),(.05,.25,.3,.7),padding=1)
        self.assertEqual(result.shape,(64,64,3))
        self.assertGreater(float(result[:,:,1].mean()),250)

    def test_edge_crop_reflects_source_instead_of_black_padding(self):
        image=Image.new('RGB',(200,100),(130,180,210))
        result=crop_object(image,(0,.5,0,1))
        np.testing.assert_array_equal(result,np.broadcast_to([130,180,210],result.shape))

    def test_invalid_boxes_are_rejected(self):
        for box in [(0,0,0,1),(-.1,.5,0,1),(0,1,.8,.2)]:
            with self.assertRaises(ValueError):crop_object(Image.new('RGB',(64,64)),box)

    def test_training_cannot_silently_take_validation_images(self):
        from kelus.pixel_refine import partition
        with TemporaryDirectory() as temp:
            root=Path(temp)
            (root/'splits.json').write_text(json.dumps(['train']*100+['validation']*16))
            train,validation=partition(root,116)
            self.assertFalse(set(train)&set(validation))
            self.assertEqual(len(validation),16)
            with self.assertRaises(ValueError):partition(root,115)
            (root/'splits.json').write_text(json.dumps(['train']*116))
            with self.assertRaises(ValueError):partition(root,116)

    def test_refinement_updates_candidate_and_preserves_parent(self):
        import mlx.core as mx
        from kelus.gpu import AdamW
        from kelus.pixel_dit import init,save
        from kelus.pixel_refine import refine
        previous=mx.default_device();mx.set_default_device(mx.cpu)
        try:
            with TemporaryDirectory() as temp:
                root=Path(temp);parent=root/'parent';parent.mkdir();data=root/'data';data.mkdir()
                params=init(2,width=8,depth=1,heads=2,seed=12)
                config={'subjects':['Cat','Dog'],'classes':2,'width':8,'depth':1,'heads':2,'size':64,'patch':4}
                save(parent,params,params,AdamW(params),0,config,{})
                digest=hashlib.sha256((parent/'latest.npz').read_bytes()).hexdigest()
                pixels=np.random.default_rng(13).integers(0,256,(116,64,64,3),dtype=np.uint8)
                np.save(data/'images.npy',pixels);np.save(data/'labels.npy',np.arange(116)%2)
                splits=['train']*100+['validation']*16
                (data/'splits.json').write_text(json.dumps(splits))
                (data/'manifest.json').write_text(json.dumps({'subjects':['Cat','Dog']}))
                (data/'sources.jsonl').write_text(''.join(json.dumps({'image_id':str(i),'split':split,
                    'pixels_sha256':hashlib.sha256(pixels[i].tobytes()).hexdigest()})+'\n' for i,split in enumerate(splits)))
                run=root/'candidate'
                refine(SimpleNamespace(parent=parent,data=data,run=run,steps=2,max_seconds=60,batch=2,lr=.001,memory_gb=1))
                state=json.loads((run/'status.json').read_text())
                self.assertEqual(state['state'],'complete');self.assertEqual(state['additional_step'],2)
                self.assertTrue(np.isfinite(state['validation_loss']))
                self.assertEqual(digest,hashlib.sha256((parent/'latest.npz').read_bytes()).hexdigest())
                with np.load(run/'latest.npz') as candidate,np.load(parent/'latest.npz') as original:
                    self.assertTrue(any(not np.array_equal(candidate[k],original[k]) for k in candidate.files if k.startswith('p.')))
                self.assertTrue((run/'best/latest.npz').exists())
        finally:mx.set_default_device(previous)


if __name__=='__main__':unittest.main()
