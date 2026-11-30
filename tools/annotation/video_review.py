"""Serve a growing private review queue without exposing classifier outputs."""
import argparse
import json
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse,parse_qs

from PIL import Image
from camera_glasses.annotation.labels import latest,validate_annotation
from tools.annotation.serve import HTML


def page():
    html=HTML.replace('<h1>촬영용 렌즈를 확인하는 주석</h1>',
        '<h1>영상에서 촬영용 렌즈 확인</h1><p>모델의 점수와 선택한 위치는 표시하지 않습니다. 확실하지 않으면 확인이 필요함으로 남기세요. 자료가 추가되는 동안 목록을 새로고침할 수 있습니다.</p><p id="progress"></p>')
    html=html.replace('<span id="info"></span>', '<button onclick="loadItem(i)">목록 새로고침</button><a id="source" target="_blank" rel="noopener">원본 영상 보기</a> <span id="info"></span>')
    html=html.replace("+' · 원래 라벨='+item.label",'')
    html=html.replace("objects=item.saved?.objects||[];","objects=item.saved?.objects||[];el('source').href=item.source_url||'#';")
    html=html.replace('loadItem(0);',"setInterval(async()=>{let p=await(await fetch('/api/progress')).json();el('progress').textContent='준비된 프레임 '+p.total+'장 · 저장 '+p.saved+'장 · 참고 자료를 대조한 기록 '+p.confirmed+'장';},5000);loadItem(0);")
    return html


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--review-root',required=True);parser.add_argument('--port',type=int,default=17884)
    args=parser.parse_args();root=Path(args.review_root);output=root/'annotations.jsonl'
    def rows():return json.loads((root/'metadata.json').read_text())['rows']
    class Handler(BaseHTTPRequestHandler):
        def reply(self,status,body,kind='application/json'):
            if isinstance(body,dict):body=json.dumps(body,ensure_ascii=False).encode()
            if isinstance(body,str):body=body.encode()
            self.send_response(status);self.send_header('Content-Type',kind);self.send_header('Cache-Control','no-store');self.end_headers();self.wfile.write(body)
        def do_GET(self):
            url=urlparse(self.path)
            if url.path=='/':return self.reply(200,page(),'text/html; charset=utf-8')
            if url.path=='/api/progress':
                saved=latest(output)
                return self.reply(200,dict(total=len(rows()),saved=len(saved),confirmed=sum(v['status']=='confirmed' for v in saved.values()),
                    visible_apertures=sum(v['status']=='confirmed' and v['visibility']=='visible' for v in saved.values())))
            try:
                current=rows();index=int(parse_qs(url.query)['i'][0]);row=current[index]
                if index<0:raise IndexError()
                if url.path=='/image':return self.reply(200,Path(row['path']).read_bytes(),'image/png')
                if url.path=='/api/item':return self.reply(200,dict(total=len(current),sample_id=row['sample_id'],label=row['label'],
                    source_url=row['source_url'],product_name=f"{row['case_id']} / {row['time']:.1f}s",saved=latest(output).get(row['sample_id'])))
            except (KeyError,ValueError,IndexError):pass
            self.reply(404,dict(error='자료가 아직 준비되지 않았습니다.'))
        def do_POST(self):
            if self.path!='/api/save':return self.reply(404,dict(error='Not found'))
            if self.headers.get('Content-Type')!='application/json':return self.reply(400,dict(error='Expected JSON'))
            try:
                length=int(self.headers.get('Content-Length','0'))
                if not 0<length<100000:raise ValueError('Invalid request size')
                value=json.loads(self.rfile.read(length));current=rows();index=int(value['index'])
                if not 0<=index<len(current):raise ValueError('Invalid index')
                row=current[index]
                if value.get('reference_checked') and not str(value.get('reference','')).strip():
                    raise ValueError('확인한 제품 자료의 주소나 메모를 적어 주세요.')
                with Image.open(row['path']) as image:width,height=image.size
                record=validate_annotation(value,row,width,height)
                with output.open('a') as stream:stream.write(json.dumps(record,ensure_ascii=False)+'\n')
                self.reply(200,dict(status=record['status']))
            except (ValueError,KeyError,TypeError) as error:self.reply(400,dict(error=str(error)))
        def log_message(self,*args):pass
    print(f'Private blinded review: http://127.0.0.1:{args.port}',flush=True)
    ThreadingHTTPServer(('127.0.0.1',args.port),Handler).serve_forever()


if __name__=='__main__':main()
