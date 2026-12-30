import os
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image
from std_msgs.msg import String
from vision_msgs.msg import Detection2DArray, Detection2D, ObjectHypothesisWithPose
from cv_bridge import CvBridge
import cv2
from ultralytics import YOLO


class DeteksiNode(Node):
    def __init__(self):
        super().__init__("deteksi_sampah")
        self.declare_parameter("model", "best.engine")
        self.declare_parameter("imgsz", 416)
        self.declare_parameter("conf", 0.5)          # dari kurva F1 pertemuan 8
        self.declare_parameter("topik_kamera", "/image_raw")
        self.declare_parameter("folder_ragu", "")    # isi untuk menyimpan frame yang meragukan
        self.declare_parameter("device", "0")        # "0" = GPU/Jetson, "cpu" = laptop tanpa GPU NVIDIA
        p = lambda n: self.get_parameter(n).value
        self.model = YOLO(p("model"), task="detect")
        self.imgsz, self.conf, self.folder, self.device = p("imgsz"), p("conf"), p("folder_ragu"), p("device")
        self.bridge = CvBridge()
        self.create_subscription(Image, p("topik_kamera"), self.terima, 1)  # antrean 1: buang frame lama
        self.pub = self.create_publisher(Detection2DArray, "/deteksi", 10)
        self.pub_aksi = self.create_publisher(String, "/aksi_pemilah", 10)
        self.latency, self.n = [], 0

    def terima(self, msg):
        frame = self.bridge.imgmsg_to_cv2(msg, "bgr8")
        if frame is None or frame.size == 0:
            return
        r = self.model.predict(frame, imgsz=self.imgsz, conf=self.conf, device=self.device, verbose=False)[0]
        out = Detection2DArray(header=msg.header)
        for (x, y, w, h), c, s in zip(r.boxes.xywh.tolist(), r.boxes.cls.tolist(), r.boxes.conf.tolist()):
            d = Detection2D(header=msg.header)
            d.bbox.center.position.x, d.bbox.center.position.y = x, y
            d.bbox.size_x, d.bbox.size_y = w, h
            hyp = ObjectHypothesisWithPose()
            hyp.hypothesis.class_id, hyp.hypothesis.score = r.names[int(c)], float(s)
            d.results.append(hyp)
            out.detections.append(d)
        self.pub.publish(out)

        skor = [d.results[0].hypothesis.score for d in out.detections]
        if skor:
            terbaik = out.detections[skor.index(max(skor))]
            self.pub_aksi.publish(String(data=terbaik.results[0].hypothesis.class_id))
        self.n += 1
        if self.folder and (not skor or max(skor) < self.conf + 0.15) and self.n % 10 == 0:
            os.makedirs(self.folder, exist_ok=True)
            cv2.imwrite(os.path.join(self.folder, f"ragu_{msg.header.stamp.sec}_{self.n}.jpg"), frame)

        # latency end-to-end: dari stempel waktu kamera sampai hasil terbit
        t = msg.header.stamp.sec * 1e9 + msg.header.stamp.nanosec
        self.latency.append((self.get_clock().now().nanoseconds - t) / 1e6)
        if len(self.latency) == 100:
            l = sorted(self.latency)
            self.get_logger().info(f"latency end-to-end: rata {sum(l) / 100:.1f} ms, p95 {l[94]:.1f} ms")
            self.latency = []


def main():
    rclpy.init()
    rclpy.spin(DeteksiNode())


if __name__ == "__main__":
    main()
