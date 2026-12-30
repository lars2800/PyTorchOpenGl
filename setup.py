import os
import subprocess

from setuptools import setup, Extension
from setuptools.command.build_ext import build_ext

class CMakeExtension(Extension):
    def __init__(self, name):
        super().__init__(name, sources=[])

class CMakeBuild(build_ext):
    def get_ext_filename(self, fullname):
        # Use a simple filename instead of
        # _C.cp315-win_amd64.pyd
        parts = fullname.split(".")

        suffix = ".pyd" if os.name == "nt" else ".so"

        return os.path.join(*parts) + suffix

    def build_extension(self, ext):

        ext_path = os.path.abspath( self.get_ext_fullpath(ext.name) )
        ext_dir = os.path.dirname(ext_path)

        #build_dir = os.path.abspath( os.path.join(self.build_temp, ext.name.replace(".", "_")) )
        build_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "build"))

        os.makedirs(ext_dir, exist_ok=True)
        os.makedirs(build_dir, exist_ok=True)

        import torch

        cmake_args = [
            f"-DCMAKE_PREFIX_PATH={torch.utils.cmake_prefix_path}",
            f"-DCMAKE_LIBRARY_OUTPUT_DIRECTORY={ext_dir}",
            f"-DCMAKE_RUNTIME_OUTPUT_DIRECTORY={ext_dir}",
            f"-DCMAKE_LIBRARY_OUTPUT_DIRECTORY_RELEASE={ext_dir}",
            f"-DCMAKE_RUNTIME_OUTPUT_DIRECTORY_RELEASE={ext_dir}",
            f"-DCMAKE_BUILD_TYPE=Release",
        ]

        subprocess.check_call(
            [
                "cmake",
                os.path.abspath(os.path.dirname(__file__)),
                *cmake_args
            ],
            cwd=build_dir
        )

        subprocess.check_call(
            [
                "cmake",
                "--build",
                ".",
                "--config",
                "Release",
                "--parallel"
            ],
            cwd=build_dir
        )


setup(
    name="torch_opengl",
    version="1.0.0",

    packages=["torch_opengl"],

    ext_modules=[
        CMakeExtension("torch_opengl._C")
    ],

    cmdclass={
        "build_ext": CMakeBuild
    },

    zip_safe=False,
)
