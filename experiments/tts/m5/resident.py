from voice import Voice
from pathlib import Path
import time
v=Voice(Path('../../../models/m5'),bb_threads=2,depth_threads=6,voice_b=True,codec_threads=4)
assert sum(map(len,v.speak('你好，很高兴见到你。',early=True)))>0
print('READY',flush=True)
time.sleep(600)
