import subprocess, sys, itertools
R = "안녕하세요 저는 요즘 인공지능으로 제 목소리를 만들어 보고 있어요"
texts = {
 "t1": "내일 아침에는 일찍 일어나서 산책을 하고, 점심에는 친구들과 맛있는 파스타를 먹을 계획이에요.",
 "t2": "이 프로젝트는 제 목소리를 학습한 모델로, 입력한 글을 자연스러운 음성으로 읽어 줍니다. 생각보다 훨씬 잘 되는 것 같아요.",
 "t3": "혹시 지금 몇 시인지 알려주실 수 있나요? 오늘은 정말 정신없는 하루였어요!",
}
sov = ["me_e4_s72", "me_e6_s108", "me_e8_s144"]
gpts = ["me-e8", "me-e12"]
for s, g in itertools.product(sov, gpts):
    for k, t in texts.items():
        out = f"outputs/ft2/{s}__{g}__{k}.wav"
        ext = "pth"
        gp = f"weights/{g}.ckpt"
        r = subprocess.run([".venv-sovits/bin/python","sovits_synth.py","--version","v2Pro","--sovits",f"weights/{s}.pth","--gpt",gp,"--ref","refs/ref_a.wav","--ref-text",R,"--text",t,"--out",out],capture_output=True,text=True)
        print(out, r.stdout.strip().splitlines()[-1] if r.stdout.strip() else r.stderr[-200:], flush=True)
