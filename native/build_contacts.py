"""Build the small Gazebo contact accessor against the active environment."""

from pathlib import Path
import os
import shlex
import subprocess
import sys
import sysconfig

import pybind11


root = Path(__file__).resolve().parents[1]
lib = Path(sys.prefix) / "lib"
env = os.environ.copy()
share = Path(sys.prefix) / "share" / "pkgconfig"
env["PKG_CONFIG_PATH"] = f"{lib / 'pkgconfig'}:{share}:{env.get('PKG_CONFIG_PATH', '')}"
flags = shlex.split(subprocess.check_output(
    ["pkg-config", "--cflags", "gz-msgs10", "gz-common5", "gz-math7",
     "sdformat14"], env=env, text=True, timeout=30
))
output = root / "reach" / ("_contacts" + sysconfig.get_config_var("EXT_SUFFIX"))
subprocess.run([
    *shlex.split(os.environ.get("CXX", "c++")), "-std=c++17", "-O2", "-shared", "-fPIC",
    f"-I{pybind11.get_include()}", f"-I{sysconfig.get_path('include')}",
    f"-I{Path(sys.prefix) / 'include' / 'gz' / 'sim8'}",
    str(root / "native" / "contacts.cc"), "-o", str(output),
    *flags, f"-L{lib}", "-lgz-sim8", "-lgz-msgs10", "-lgz-common5", "-lprotobuf",
    f"-Wl,-rpath,{lib}",
], check=True)
print(f"Built {output.name}")
