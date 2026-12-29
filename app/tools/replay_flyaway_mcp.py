"""Replay a local flyaway acceptance run via the real stdio MCP entry point."""
from __future__ import annotations

import argparse
import asyncio
import json
import os
from pathlib import Path
import sys
import time

import cv2
import numpy as np


async def replay(folder, app):
    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client

    doc = json.loads((folder/'record.json').read_text(encoding='utf8'))
    dst = folder/'mcp'
    dst.mkdir()
    env = {k: v for k, v in os.environ.items() if k.startswith(('SILVERLAY_', 'QINGYING_'))
           or k in {'LD_LIBRARY_PATH', 'OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'QT_QPA_PLATFORM',
                    'SYSTEMROOT', 'LOCALAPPDATA', 'TEMP', 'TMP', 'APPDATA', 'PATH', 'USERPROFILE'}}
    env['SILVERLAY_HOME'] = str(dst/'settings')
    config = StdioServerParameters(command=sys.executable, args=['-B', '-X', 'utf8', str(app/'mcp_main.py')],
                                   cwd=str(app), env=env)
    revision = 0
    with (dst/'session.log').open('x', encoding='utf8') as log, (dst/'calls.jsonl').open('x') as calls:
        async with stdio_client(config, errlog=log) as streams, ClientSession(*streams) as client:
            status = await client.initialize()
            print(status.server_info.name, status.protocol_version, flush=True)

            async def call(name, **kwargs):
                nonlocal revision
                start = time.perf_counter()
                response = await client.call_tool(name, dict(expected_revision=revision, **kwargs))
                result = response.structured_content
                if response.is_error or not isinstance(result, dict):
                    raise RuntimeError(name+' '+str(response.content))
                revision = result['revision']
                row = dict(name=name, revision=revision, seconds=round(time.perf_counter()-start, 4))
                if 'retouch_counts' in result:
                    for key in ('hair_cleanup', 'hair_restore'):
                        row[key] = result['retouch_counts'][key]
                print(json.dumps(row), file=calls, flush=True)
                print(row, flush=True)
                return result

            opened = await call('open_photo', path=doc['source']['path'])
            assert opened['source']['sha256'] == doc['source']['sha256']
            faces = await call('detect_faces')
            assert len(faces['faces']) == 1
            previous = await call('select_face', face_id=0)
            params = {k: doc['params'].get(k, previous['params'][k]) for k in
                      ('hair_stray_face', 'hair_stray_background', 'hair_cleanup_amount')}
            if any(previous['params'][k] != v for k, v in params.items()):
                previous = await call('set_parameters', patch=params)
            for key in ('hair_restore', 'hair_cleanup'):
                if records := doc['portrait_state'].get(key):
                    applied = await call('set_retouch_state', patch={key: records})
                    assert applied['retouch_counts'][key] == len(records)
                    assert (await call('undo'))['retouch_counts'] == previous['retouch_counts']
                    previous = await call('redo')
                    assert previous['retouch_counts'] == applied['retouch_counts']
            saved = dst/'record.json'
            await call('save_recipe', path=str(saved))
            for where in ('direct', 'reopened'):
                if where == 'reopened':
                    reloaded = await call('load_recipe', path=str(saved))
                    assert reloaded['retouch_counts'] == previous['retouch_counts']
                photo = dst/(where+'.png')
                await call('export_photo', path=str(photo), profile='srgb', depth=8)
                expected, = (folder/'first').glob('*.png')
                a, b = (cv2.imread(str(path), cv2.IMREAD_UNCHANGED) for path in (photo, expected))
                assert a is not None and b is not None and a.shape == b.shape
                assert a.dtype == b.dtype == np.uint8
                print(where, a.shape, 'differing samples', np.count_nonzero(a != b), flush=True)
                assert np.array_equal(a, b)


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('Run acceptance with assertions enabled')
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('folder', type=Path)
    cli.add_argument('--app', type=Path, default=Path(__file__).resolve().parents[1])
    args = cli.parse_args()
    asyncio.run(replay(args.folder.resolve(), args.app.resolve()))
