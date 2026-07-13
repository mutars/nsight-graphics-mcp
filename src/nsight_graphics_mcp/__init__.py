"""nsight-graphics-mcp: MCP server for NVIDIA Nsight Graphics.

Wraps the ngfx.exe, ngfx-capture.exe, ngfx-replay.exe, ngfx-rpc.exe and the
nv-aftermath-* / nv-nsight-remote-monitor binaries shipped with Nsight Graphics,
plus a code-generator for the NGFX in-app SDK headers.
"""

# Force the pure-Python protobuf backend BEFORE any protobuf import.
#
# The BinaryReplay RPC schemas are loaded as *dynamic* descriptors (built at
# runtime from FileDescriptorProto blobs extracted from the Nsight binaries;
# see proto_descriptors.py). The default C/upb backend faults with an access
# violation when traversing the large replies these produce — e.g. the ~48k-entry
# CurrentTargetDetails or the 175k-object ObjectEnumeration — because deep
# sub-message access under GC pressure frees arena memory still in use. The
# pure-Python implementation cannot segfault; the speed cost is negligible for
# this tool's interactive use (a full replay + export round-trip is ~20s). Set
# via ``setdefault`` so an explicit environment override still wins.
import os as _os

_os.environ.setdefault("PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION", "python")

__version__ = "0.1.0"
