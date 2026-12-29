import numpy as np
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image, CameraInfo
from vision_msgs.msg import Detection2DArray
from geometry_msgs.msg import PointStamped
from cv_bridge import CvBridge
from message_filters import Subscriber, ApproximateTimeSynchronizer


def posisi_dan_arah(depth_m, cx_box, cy_box, w, h, K, tebal=0.05):
    """Posisi 3D (m) dan sudut sumbu utama objek (derajat) dari kotak deteksi dan citra depth."""
    fx, fy, cx, cy = K[0], K[4], K[2], K[5]
    H, W = depth_m.shape
    u0, u1 = int(max(cx_box - w / 2, 0)), int(min(cx_box + w / 2, W))
    v0, v1 = int(max(cy_box - h / 2, 0)), int(min(cy_box + h / 2, H))
    v, u = np.mgrid[v0:v1, u0:u1]
    z = depth_m[v0:v1, u0:u1]
    ok = z > 0                                   # 0 = depth tidak valid
    if ok.sum() < 20:
        return None
    zm = np.percentile(z[ok], 10)                # objek lebih dekat ke kamera daripada latar
    ok &= np.abs(z - zm) < tebal                 # buang latar belakang di dalam kotak
    if ok.sum() < 20:
        return None
    X = (u[ok] - cx) * z[ok] / fx
    Y = (v[ok] - cy) * z[ok] / fy
    P = np.stack([X, Y, z[ok]], axis=1)
    pusat = P.mean(axis=0)
    _, _, vt = np.linalg.svd(P[:, :2] - pusat[:2], full_matrices=False)   # PCA di bidang gambar
    sudut = float(np.degrees(np.arctan2(vt[0, 1], vt[0, 0])))
    return pusat, sudut


class Posisi3DNode(Node):
    def __init__(self):
        super().__init__("posisi3d")
        self.declare_parameter("topik_depth", "/camera/camera/aligned_depth_to_color/image_raw")
        self.declare_parameter("topik_info", "/camera/camera/color/camera_info")
        self.bridge, self.K = CvBridge(), None
        self.create_subscription(CameraInfo, self.get_parameter("topik_info").value, self.info, 1)
        sinkron = ApproximateTimeSynchronizer(
            [Subscriber(self, Detection2DArray, "/deteksi"),
             Subscriber(self, Image, self.get_parameter("topik_depth").value)], queue_size=5, slop=0.05)
        sinkron.registerCallback(self.olah)
        self.pub = self.create_publisher(PointStamped, "/posisi_objek", 10)

    def info(self, msg):
        self.K = list(msg.k)

    def olah(self, det, depth_msg):
        if self.K is None:
            return
        depth = self.bridge.imgmsg_to_cv2(depth_msg, "passthrough").astype(np.float32)
        if depth_msg.encoding == "16UC1":
            depth /= 1000.0                     # mm -> m
        for d in det.detections:
            b = d.bbox
            hasil = posisi_dan_arah(depth, b.center.position.x, b.center.position.y, b.size_x, b.size_y, self.K)
            if hasil is None:
                continue
            (x, y, z), sudut = hasil
            p = PointStamped(header=depth_msg.header)
            p.point.x, p.point.y, p.point.z = float(x), float(y), float(z)
            self.pub.publish(p)
            kelas = d.results[0].hypothesis.class_id if d.results else "?"
            self.get_logger().info(f"{kelas}: X {x:.3f} Y {y:.3f} Z {z:.3f} m, sudut {sudut:.0f} derajat")


def main():
    rclpy.init()
    rclpy.spin(Posisi3DNode())


if __name__ == "__main__":
    main()
