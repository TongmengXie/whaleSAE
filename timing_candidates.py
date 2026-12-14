"""Generate provisional waveform-only click proposals for independent review."""
import argparse
import csv
from pathlib import Path
import numpy as np
import soundfile as sf
from scipy.signal import butter, sosfilt, find_peaks


def main(folder, dest):
    with dest.open('w', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['clip','candidate_times_s','candidate_span_s','ici_fractions_of_span','status'])
        for path in sorted(folder.glob('*.wav')):
            audio, rate = sf.read(path, always_2d=True)
            filt = butter(3,[2000,16000],btype='bandpass',fs=rate,output='sos')
            power = (sosfilt(filt,audio,axis=0)**2).mean(axis=1)
            env = np.sqrt(np.convolve(power,np.ones(round(.002*rate))/round(.002*rate),'same'))
            med = np.median(env)
            threshold = max(med+8*np.median(np.abs(env-med)), .12*env.max())
            peaks = find_peaks(env,height=threshold,distance=round(.025*rate))[0]/rate
            span = np.ptp(peaks) if len(peaks)>1 else None
            fmt = lambda x:' '.join('%.5f'%v for v in x)
            writer.writerow([path.name,fmt(peaks),span,fmt(np.diff(peaks)/span) if span else '',
                             'provisional; verify coda boundaries, echoes and overlaps'])


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('folder',type=Path)
    p.add_argument('dest',type=Path)
    args=p.parse_args()
    main(args.folder,args.dest)
