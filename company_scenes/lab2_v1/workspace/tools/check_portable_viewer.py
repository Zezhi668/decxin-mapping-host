#!/usr/bin/env python3
"""Exercise a real browser over CDP; screenshots and actual Gaussian-load proof."""
import argparse
import asyncio
import base64
import json
from pathlib import Path
import time
from urllib.request import urlopen
import websockets


async def verify(args):
    targets=json.load(urlopen(f'http://127.0.0.1:{args.cdp}/json/list'))
    target=next(t for t in targets if t['type']=='page')
    errors=[];requests=[];counter=0
    async with websockets.connect(target['webSocketDebuggerUrl'],max_size=30000000) as ws:
        async def call(method,params=None):
            nonlocal counter
            counter+=1;ident=counter
            await ws.send(json.dumps(dict(id=ident,method=method,params=params or {})))
            while True:
                message=json.loads(await ws.recv())
                if message.get('id')==ident:
                    if 'error' in message:raise RuntimeError(message['error'])
                    return message.get('result',{})
                if message.get('method')=='Runtime.exceptionThrown':errors.append(message['params'])
                if message.get('method')=='Network.requestWillBeSent':requests.append(message['params']['request']['url'])
                if message.get('method')=='Fetch.requestPaused':
                    paused=message['params'];url=paused['request']['url']
                    path=url.split('/assets/',1)[-1]
                    counter+=1
                    await ws.send(json.dumps(dict(id=counter,method='Fetch.continueRequest',params=dict(requestId=paused['requestId'],url=args.asset_base+'/'+path))))
        await call('Page.enable');await call('Runtime.enable');await call('Network.enable')
        if args.asset_base:await call('Fetch.enable',dict(patterns=[dict(urlPattern='*/assets/*')]))
        await call('Emulation.setDeviceMetricsOverride',dict(width=1280,height=900,deviceScaleFactor=1,mobile=False))
        reports=[];args.output.mkdir(parents=True,exist_ok=True)
        for scene in args.scenes:
            await call('Page.navigate',dict(url=args.url+'/?scene='+scene))
            deadline=time.monotonic()+args.timeout;diag=None
            while time.monotonic()<deadline:
                result=await call('Runtime.evaluate',dict(expression='JSON.stringify(window.demoDiagnostics || {})',returnByValue=True))
                diag=json.loads(result['result'].get('value','{}'))
                if diag.get('error'):raise RuntimeError(diag)
                if diag.get('scene')==scene and diag.get('mapLoaded') and diag.get('cameraVisible'):break
                await asyncio.sleep(1)
            assert diag and diag.get('mapLoaded') and diag.get('axes') and diag.get('cameraVisible'),(diag,errors)
            screenshot=await call('Page.captureScreenshot',dict(format='png',fromSurface=False))
            (args.output/f'OfflineViewer_{scene}.png').write_bytes(base64.b64decode(screenshot['data']))
            reports.append(diag);print(json.dumps(diag),flush=True)
        allowed=[args.url+'/']+([args.asset_base+'/'] if args.asset_base else [])
        external=[u for u in requests if u.startswith(('https:','http:')) and not any(u.startswith(prefix) for prefix in allowed)]
        report=dict(passed=not errors and not external,scenes=reports,uncaught_errors=errors,
            external_requests=external,network_requests=len(requests),rtx_rendering_used=False,
            local_asset_mirror=args.asset_base or None)
        (args.output/'OfflineBrowserVerification.json').write_text(json.dumps(report,indent=2)+'\n')
        assert report['passed'],report


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--cdp',type=int,default=9233)
    p.add_argument('--url',default='http://127.0.0.1:8080');p.add_argument('--scenes',nargs='+',default=['lobby','lab'])
    p.add_argument('--output',type=Path,default=Path('output/portable'));p.add_argument('--timeout',type=int,default=240)
    p.add_argument('--asset-base',help='Optional local mirror of the identical verified PLYs, for slow SSH test links')
    asyncio.run(verify(p.parse_args()))
