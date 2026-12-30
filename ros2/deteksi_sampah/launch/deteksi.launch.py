"""Launch file ROS2 (video + ONNX CPU) untuk Pertemuan 12.

Salin ke: <BASE>/ros2_ws/src/deteksi_sampah/launch/deteksi.launch.py
Atur env var RET503_BASE jika lokasi folder proyek berbeda.
"""
import os
from launch import LaunchDescription
from launch_ros.actions import Node

BASE = os.environ.get(
    "RET503_BASE",
    os.path.expanduser("~/Documents/kuliah/503_cvdeeplearning"),
)


def generate_launch_description():
    return LaunchDescription([
        Node(
            package="image_publisher",
            executable="image_publisher_node",
            arguments=[f"{BASE}/video_uji.mp4"],
            parameters=[{"publish_rate": 10.0}],
        ),
        Node(
            package="deteksi_sampah",
            executable="deteksi_node",
            parameters=[{
                "model": f"{BASE}/model/best.onnx",
                "imgsz": 416,
                "conf": 0.33,  # puncak F1 (0.98 pada conf 0.329) dari BoxF1_curve.png
                "device": "cpu",
                "folder_ragu": f"{BASE}/logs",
            }],
        ),
    ])
