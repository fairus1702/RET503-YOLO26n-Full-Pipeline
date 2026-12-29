"""Launch file ROS2 Jalur B (video + ONNX CPU) untuk Pertemuan 12.

Salin ke: ~/ros2_ws/src/deteksi_sampah/launch/deteksi.launch.py
Pastikan model deploy ada di ~/model/best.onnx dan video uji di ~/video_uji.mp4.
"""
import os
from launch import LaunchDescription
from launch_ros.actions import Node

HOME = os.path.expanduser("~")


def generate_launch_description():
    return LaunchDescription([
        Node(
            package="image_publisher",
            executable="image_publisher_node",
            arguments=[f"{HOME}/video_uji.mp4"],
            parameters=[{"publish_rate": 10.0}],
        ),
        Node(
            package="deteksi_sampah",
            executable="deteksi_node",
            parameters=[{
                "model": f"{HOME}/model/best.onnx",
                "imgsz": 416,
                "conf": 0.33,  # puncak F1 (0.98 pada conf 0.329) dari BoxF1_curve.png
                "device": "cpu",
                "folder_ragu": f"{HOME}/logs",
            }],
        ),
    ])
