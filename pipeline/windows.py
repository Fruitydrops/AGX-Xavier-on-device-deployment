"""Arrival-only replay of Face OS buffered RoboTalker dialogue (c7f2144)."""
def measure(blocks,done,rate=24000):
    total=0;windows=[];target=rate*7//5;first=blocks[0][0];mode='normal';marks={};committed=0
    for t,n,offset in blocks:
        assert total==offset and n>0 and t<=done
        total+=n
        for seconds in (1,1.4,3,6,9):
            if total>=round(rate*seconds):marks.setdefault(str(seconds),t)
        if not windows and rate<=total<target and t-first<=200:
            target=rate;mode='burst'
        while total>=target:
            windows.append(t)
            committed=rate if len(windows)==1 else (len(windows)-1)*3*rate
            target=rate*3*len(windows)
    if total>committed:
        if not windows:mode='short'
        windows.append(done)
    # Earliest first-window start to keep all future windows on a 1/2/3 s cadence.
    debt=max([0]+[t-windows[0]-(1 if i==1 else 3*(i-1))*1000 for i,t in enumerate(windows) if i])
    return dict(first=first,ttfw=windows[0],mode=mode,marks=marks,windows=windows,audio_ms=round(total*1000/rate,1),debt=round(debt,1))
