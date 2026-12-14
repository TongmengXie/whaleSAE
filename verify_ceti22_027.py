"""Verify the pinned CETI22-027 source pair and export recording-relative click rows."""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import soundfile as sf
import xlrd

from prepare_recordings import sha256

ID = 'CETI22-027'
AUDIO_HASH = 'd662113d80a4e948a542ce546e5f3728b8a06cdb62dc746ebe7996677df42ed2'
XLS_HASH = '79f557db0600df821e93bb48e0f79bc99f14704427545691d7debdca40bd7dfd'


def main(root):
    audio = root/'source'/f'{ID}.WAV'
    annotation = root/'source'/f'{ID}.xls'
    if sha256(audio) != AUDIO_HASH or sha256(annotation) != XLS_HASH:
        raise ValueError('Source fingerprint changed')
    sheet = xlrd.open_workbook(str(annotation)).sheet_by_name('Sheet1')
    events = []
    for row in range(sheet.nrows):
        times = [v for v in sheet.row_values(row) if v != '']
        if not times or not all(isinstance(v,float) for v in times) or sorted(set(times)) != times:
            raise ValueError(f'Unexpected timestamp row {row+1}')
        events.extend((ID, f'Sheet1-row-{row+1}', t) for t in times)
    times = np.array([event[-1] for event in events])
    with sf.SoundFile(str(audio)) as stream:
        rate = stream.samplerate
        if min(times) < 0 or max(times) >= len(stream)/rate:
            raise ValueError('Outside recording')
        # Compare annotation windows against nearby offsets on the same two channels.
        offsets = np.arange(-50,51,2)
        peaks = []
        for t in times:
            stream.seek(round(t*rate) - round(.051*rate))
            block = stream.read(round(.102*rate),dtype='float32',always_2d=True)
            peaks.append([np.abs(block[round((o+50)*rate/1000):round((o+52)*rate/1000)]).max() for o in offsets])
    peaks = np.array(peaks)
    profile = np.median(peaks,axis=0)
    flank = np.median(peaks[:,np.abs(offsets)>=20],axis=1)
    center = peaks[:,np.abs(offsets)<=4].max(axis=1)
    fig,axes = plt.subplots(2,1,figsize=(8,5),constrained_layout=True)
    axes[0].plot(offsets,profile)
    axes[0].axvline(0,color='grey',ls='--')
    axes[0].set(xlabel='Time from workbook click (ms)',ylabel='Median 2-ms peak amplitude')
    with sf.SoundFile(str(audio)) as stream:
        t0=events[0][-1]-.05
        stream.seek(round(t0*rate))
        wave=stream.read(round(.35*rate),always_2d=True)
    axes[1].plot(t0+np.arange(len(wave))/rate,wave[:,0],lw=.45)
    for _,row,t in events:
        if row==events[0][1]:
            axes[1].axvline(t,color='tab:red',alpha=.55,lw=.8)
    axes[1].set(xlabel='Recording time (s), first workbook row',ylabel='Channel 1 amplitude')
    fig.savefig(root/'alignment.png',dpi=150)
    plt.close(fig)
    with (root/'recordings.csv').open('w',newline='') as f:
        w=csv.writer(f)
        w.writerow(['recording_id','audio_path','annotation_path','audio_sha256','annotation_sha256','session_id','label_source','review_status'])
        w.writerow([ID,'source/'+audio.name,'source/'+annotation.name,AUDIO_HASH,XLS_HASH,'','Yally_recordings/Haifa_Annotations','published_reference'])
    with (root/'events.csv').open('w',newline='') as f:
        w=csv.writer(f)
        w.writerow(['recording_id','coda_id','click_time_s'])
        w.writerows(events)
    print(len(times),sheet.nrows,min(times),max(times),'median profile peak (ms)',offsets[profile.argmax()],
          'median center/flank amplitude ratio',np.median(center/np.maximum(flank,1e-12)))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    main(parser.parse_args().root)
