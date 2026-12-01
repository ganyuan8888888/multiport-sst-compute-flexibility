"""Read the dated NP15 vector trace in the public CAISO daily market report.

Prices are digitized, not the settlement feed. The 24 vertices are transformed
by the PDF's printed grid, then the printed ON/OFF block statistics are used
as an independent check. Retain the actual PDF and checksum for each date.
"""
from datetime import date
from hashlib import sha256
import re
import fitz
import numpy as np
import pandas as pd
import requests
from inputs import DATA,OUT

def prices_for_day(day):
    url=f"https://www.caiso.com/documents/day-aheaddailymarketwatchmay{day:02d}_2017.pdf"
    directory=DATA/"caiso_2017"
    directory.mkdir(exist_ok=True)
    path=directory/url.rsplit("/",1)[1]
    if not path.exists():
        response=requests.get(url,timeout=30);response.raise_for_status()
        if not response.content.startswith(b"%PDF"):raise IOError(url)
        path.write_bytes(response.content)
    with fitz.open(path) as doc:
        page=doc[0];words=page.get_text("words");paths=page.get_drawings()
        if f"05/{day:02d}/17" not in page.get_text():raise ValueError("Operating date does not match filename")
        blue=[s for s in paths if s["color"]==(0.,0.,1.) and s["rect"].x0>300 and s["rect"].y1<255 and
              len(s["items"])==23 and all(i[0]=="l" for i in s["items"])]
        if len(blue)!=1:raise ValueError((path,"NP15 curve",len(blue)))
        items=blue[0]["items"];xy=np.array([tuple(it[1]) for it in items]+[tuple(items[-1][2])])
        if np.any(np.diff(xy[:,0])<=0):raise ValueError("Nonchronological price vertices")
        axis=[]
        for s in paths:
            r=s["rect"]
            if s["color"]!=(0.,0.,0.) or r.width<210 or r.height>1.e-4 or not 310<r.x0<351 or not 116<r.y0<251:continue
            candidates=[w for w in words if r.x0-22<w[2]<r.x0 and
                        abs((w[1]+w[3])*.5-r.y0)<4 and re.fullmatch(r"-?\d+(?:\.\d+)?",w[4])]
            if len(candidates)==1:axis.append((r.y0,float(candidates[0][4])))
        axis=np.unique(axis,axis=0)
        if len(axis)<4:raise ValueError((path,"Insufficient scale marks"))
        slope,b=np.polyfit(axis[:,0],axis[:,1],1)
        if slope>=0:raise ValueError("Flipped PDF price scale")
        price=slope*xy[:,1]+b
        stats={}
        for word in words:
            if word[4] not in ("ON","OFF") or word[0]>42:continue
            fields=sorted([w for w in words if 36<w[0]<119 and abs(w[1]-word[1])<2 and re.fullmatch(r"-?\d+\.\d+",w[4])],key=lambda w:w[0])
            if len(fields)==3:stats[word[4]]=[float(w[4]) for w in fields]
        if "OFF" not in stats:raise ValueError((path,"missing printed NP15 block"))
        on=(np.arange(1,25)>=7)&(np.arange(1,25)<=22) if "ON" in stats else np.zeros(24,bool)
        error=[]
        for typ,s in stats.items():
            part=price[on if typ=="ON" else ~on]
            error+=list(abs(np.array([part.max(),part.mean(),part.min()])-s))
        # A half-point PDF coordinate and largest fitted grid residual bound the
        # digitization; retain the observed printed-statistic discrepancy as well.
        bound=abs(slope)*.6+np.max(abs(axis[:,1]-(axis[:,0]*slope+b)))+.01
        if max(error)>bound+.10:raise ArithmeticError((path.name,max(error),bound))
    dt=date(2017,5,day).isoformat()
    return [dict(date=dt,hour=h,NP15_USD_MWh=v,price_resolution_USD_MWh=bound,
                 block_max_error_USD_MWh=max(error),source=url,sha256=sha256(path.read_bytes()).hexdigest())
                 for h,v in enumerate(price)]

def collect():
    rows=[row for dd in range(2,32) for row in prices_for_day(dd)]
    data=pd.DataFrame(rows)
    if len(data)!=720 or data.sha256.nunique()!=30:raise ArithmeticError("Missing distinct hourly price reports")
    data.to_csv(OUT/"historic_np15_hourly.csv",index=False)
    print("30 dated NP15 reports",data.block_max_error_USD_MWh.max(),"USD/MWh maximum discrepancy against printed summary",flush=True)

if __name__=="__main__":collect()
