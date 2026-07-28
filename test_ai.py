import requests
import time

URL = "http://localhost:8001/sessions/start"
rtsp = "D:\\CMC-DATN-AI\\p1202_kichban3.mp4"

print(f"Starting session for: {rtsp}")
try:
    res = requests.post(URL, json={"rtsp_url": rtsp})
    if res.status_code == 200:
        session_id = res.json().get("session_id")
        print(f"Session started: {session_id}")
        
        while True:
            stats_res = requests.get(f"http://localhost:8001/sessions/{session_id}/stats")
            if stats_res.status_code == 404:
                print(f"Session {session_id} ended automatically!")
                break
            
            stats = stats_res.json()
            sec_idx = stats.get('sec_idx', 0)
            print(f"[{sec_idx}s] Processing... tsii_live: {stats.get('tsii_live')}")
            time.sleep(2)
    else:
        print("Failed to start:", res.text)
except Exception as e:
    print("Error:", e)
