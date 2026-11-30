"""Fast Twin: headless, parallel MuJoCo twin of the Real2Sim2Real G1 setup.

`from fast_twin.client import FastTwinClient` / `FastTwinPool` import only
pyzmq + msgpack + numpy; FastTwin (MuJoCo) is imported lazily."""
__version__ = "0.2.0"


def __getattr__(name):
    if name == "FastTwin":
        from .sim import FastTwin
        return FastTwin
    if name in ("FastTwinClient", "spawn_server"):
        from . import client
        return getattr(client, name)
    if name == "FastTwinPool":
        from .pool import FastTwinPool
        return FastTwinPool
    raise AttributeError(name)
