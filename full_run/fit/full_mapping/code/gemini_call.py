"""Minimal Gemini REST call; key from $GEMINI_API_KEY (never printed)."""
import os, json, urllib.request, urllib.error, time
MODEL=os.environ.get('GEMINI_MODEL','gemini-3.8-flash')
def call(prompt,model=MODEL,json_schema=None,tries=4):
    url=f'https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent'
    body={'contents':[{'role':'user','parts':[{'text':prompt}]}]}
    if json_schema: body['generationConfig']={'responseMimeType':'application/json','responseSchema':json_schema}
    for t in range(tries):
        req=urllib.request.Request(url,data=json.dumps(body).encode(),headers={'Content-Type':'application/json','x-goog-api-key':os.environ['GEMINI_API_KEY']})
        try:
            r=json.load(urllib.request.urlopen(req,timeout=600))
            return ''.join(p.get('text','') for p in r['candidates'][0]['content']['parts'] if not p.get('thought')), r.get('modelVersion'), r.get('usageMetadata')
        except urllib.error.HTTPError as e:
            msg=e.read().decode()[:400]
            if e.code in (429,500,503) and t<tries-1: time.sleep(10*(t+1)); continue
            raise RuntimeError(f'HTTP {e.code}: {msg}')
if __name__=='__main__':
    print(call('Reply with the single word: ok'))
