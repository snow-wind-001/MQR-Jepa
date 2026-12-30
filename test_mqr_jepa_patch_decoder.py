import unittest

import numpy as np
import torch

from experiments import mqr_jepa_patch_decoder as run


class TestDecoder(unittest.TestCase):
    def test_center_and_rms_agree_with_dense_fit_across_chunks(self):
        x = torch.randn(8223,192,generator=torch.Generator().manual_seed(153)).half()
        center, scale = run.normalization(x,"cpu")
        ref = x.numpy().astype(float)
        mu = ref.mean(0)
        np.testing.assert_array_equal(center.numpy(),mu.astype(np.float32))
        self.assertEqual(scale.item(),np.float32(np.sqrt(np.square(ref-mu).mean())))
        with self.assertRaises(ValueError):
            run.normalization(torch.ones(5,192),"cpu")

    def test_prediction_precedes_target_and_step(self):
        a = run.create(5,"cpu")
        b = run.create(5,"cpu")
        x = torch.randn(512,192)
        before = run.digest(a(x).detach().numpy())
        emitted = []
        for net,target in ((a,0.),(b,1.)):
            opt = torch.optim.AdamW(net.parameters(),lr=run.LR,weight_decay=run.DECAY,foreach=False)
            key, metric, norm = run.update(net,opt,x,torch.full((512,392),target))
            self.assertGreater(norm,0.)
            self.assertGreater(metric,0.)
            self.assertEqual(key,before)
            emitted.append(net(x).detach())
        self.assertFalse(torch.equal(*emitted))

    def test_positive_draw_indices_match_label_occupancy(self):
        x = np.zeros((300,2,196),dtype=np.uint8)
        x[14,1,113] = 1
        x[42,0,117] = 1
        packed = np.packbits(x.reshape(-1,392),axis=1,bitorder="little")
        visible = run.teacher.unpack(packed).reshape(-1,2,196).any(-1)
        stream = run.rp.sample(torch.from_numpy(visible),42,3).numpy()
        self.assertTrue((stream[:,:128] == 42).all())
        self.assertTrue((stream[:,128:256] == 14).all())

    def test_no_deployment_parameter_updates(self):
        net = run.create(10,"cpu").eval().requires_grad_(False)
        before = run.fit.hashes(net)
        x = torch.randn(2,256,192)
        for label in run.rp.LAYOUTS:
            net.masks(x,label)
        self.assertEqual(before,run.fit.hashes(net))


if __name__ == "__main__":
    unittest.main()
