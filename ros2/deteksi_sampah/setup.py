from setuptools import setup
from glob import glob
import os

package_name = "deteksi_sampah"
setup(
    name=package_name,
    version="0.1.0",
    packages=[package_name],
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/" + package_name]),
        ("share/" + package_name, ["package.xml"]),
        (os.path.join("share", package_name, "launch"), glob("launch/*.launch.py")),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="Fairus",
    maintainer_email="mhs@polibatam.ac.id",
    description="Deteksi objek YOLO26n",
    license="MIT",
    entry_points={"console_scripts": ["deteksi_node = deteksi_sampah.deteksi_node:main", "posisi3d_node = deteksi_sampah.posisi3d_node:main"]},
)
