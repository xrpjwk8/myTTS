import subprocess, os
R = "안녕하세요 저는 요즘 인공지능으로 제 목소리를 만들어 보고 있어요"
texts = {
 "a": "어떻게 하면 이 문제를 그렇게 쉽게 해결할 수 있을까요?",
 "b": "많이 힘들었지만 결과가 좋아서 정말 괜찮아요. 싫어하는 사람은 없을 거예요.",
 "c": "내일 아침에는 일찍 일어나서 산책을 하고, 점심에는 친구들과 맛있는 파스타를 먹을 계획이에요.",
 "d": "혹시 지금 몇 시인지 알려주실 수 있나요? 오늘은 정말 정신없는 하루였어요!",
}
models = {
 "old": ("weights/me_e8_s144.pth", "weights/me-e12.ckpt"),
 "new": ("weights2/me_e8_s152.pth", "weights2/me-e12.ckpt"),
 "new_g8": ("weights2/me_e8_s152.pth", "weights2/me-e8.ckpt"),
}
os.makedirs("outputs/ab2", exist_ok=True)
for m,(s,g) in models.items():
    for k,t in texts.items():
        out=f"outputs/ab2/{m}_{k}.wav"
        r=subprocess.run([".venv-sovits/bin/python","sovits_synth.py","--version","v2Pro","--sovits",s,"--gpt",g,"--ref","refs/ref_a.wav","--ref-text",R,"--text",t,"--out",out],capture_output=True,text=True,env=dict(os.environ,PYTORCH_ENABLE_MPS_FALLBACK="1"))
        print(out, (r.stdout.strip().splitlines() or [r.stderr[-200:]])[-1], flush=True)
