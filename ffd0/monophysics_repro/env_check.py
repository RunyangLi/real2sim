"""环境自检：能导入官方代码要用的包，Taichi 能在 GPU 上跑一个 kernel。"""
import cv2, diff_pixel_coords, geomloss, gsplat, knn, lpips, numpy, open3d, pytorch3d, torch, torchvision
import taichi as ti

print("torch", torch.__version__, "| cuda", torch.version.cuda, "| gpu", torch.cuda.get_device_name(0))
print("pytorch3d", pytorch3d.__version__, "| gsplat", gsplat.__version__, "| taichi", ti.__version__,
      "| open3d", open3d.__version__, "| numpy", numpy.__version__, "| opencv", cv2.__version__)
ti.init(arch=ti.cuda)
x = ti.field(ti.f32, shape=8)


@ti.kernel
def fill():
    for i in x:
        x[i] = i * 2.0


fill()
print("taichi on cuda:", x.to_numpy().tolist())
