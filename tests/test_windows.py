from pipeline.windows import measure

def test_windows():
    # PCM in samples; final is a separate empty packet.
    r=measure([(50,2400,0),(250,21600,2400),(600,48000,24000)],650)
    assert r['mode']=='burst' and r['windows']==[250,600]
    r=measure([(50,2400,0),(251,21600,2400),(350,9600,24000),(1500,38400,33600)],1530)
    assert r['windows']==[350,1500] and r['debt']==150
    assert measure([(200,23520,0)],340)['windows']==[340]
    assert measure([(300,33600,0)],350)['windows']==[300,350]
    assert measure([(300,144000,0)],350)['windows']==[300,300,300]
if __name__=='__main__':test_windows()
