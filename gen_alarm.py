import struct, math, wave

sample_rate = 44100
# 3 beep cepat seperti notif WA: beep-jeda-beep-jeda-beep
pattern = [120, 60, 120, 60, 200]  # ms
freq = 1000  # Hz

frames = []
for i, dur in enumerate(pattern):
    n_samples = int(sample_rate * dur / 1000)
    if i % 2 == 1:  # jeda (silent)
        frames += [0] * n_samples
    else:
        for j in range(n_samples):
            env = min(j, n_samples - j, 200) / 200.0
            val = env * math.sin(2 * math.pi * freq * j / sample_rate)
            frames.append(int(val * 28000))

out = r'D:\SEMESTER 5\PROJEK SEMESTER 5\mobile-parkir\assets\sounds\alarm_notif.wav'
with wave.open(out, 'w') as wf:
    wf.setnchannels(1)
    wf.setsampwidth(2)
    wf.setframerate(sample_rate)
    wf.writeframes(struct.pack('<' + 'h' * len(frames), *frames))

print('Berhasil:', out)
print('Durasi total:', round(len(frames) / sample_rate * 1000), 'ms')
