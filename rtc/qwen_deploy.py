"""Update a running Colab receiver between sessions, without re-pairing.

Pass the bytes of the Dive-Continuous-Colab package. The helper does not install
dependencies, download weights, touch the Android device or release a VM.
"""
import types
from io import BytesIO
from zipfile import ZipFile


def text_modules(package):
    with ZipFile(BytesIO(package)) as archive:
        def source(name):
            return archive.read(name+'.py').decode('utf-8')
        def module(name):
            mod = types.ModuleType(name)
            exec(compile(source(name), name+'.py', 'exec'), vars(mod))
            return mod
        worker = source('qwen_policy_job') + '\n' + source('qwen_context_job')
        stream = module('qwen_continuous')
        return worker, module('backend').Backend, stream.ContinuousFlow, stream.ContextClient


async def activate_text(host, Backend, ContinuousFlow, client):
    # Call on the host loop. Keep the encrypted signaling widget's host.
    old = host.backend
    async with old.signaling:
        if old.serial.locked() or old.jobs or (old.session and not old.session.closing
                                               and old.session.mode):
            raise RuntimeError('An active session is using the previous receiver')
        fresh = Backend(old.model, step=old.step, stun=old.stun,
                        text_factory=lambda peer: ContinuousFlow(peer, client))
        await fresh.start()
        if old.session and not old.session.closing:
            await old.session.stop()
        host.backend = fresh
        return 'CONTINUOUS READY'
