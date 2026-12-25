#!/usr/bin/env python3
"""Manual no-load relay test/control for 4 relay inputs.

GPIO BCM map based on the project's current wiring: CH1=5, CH2=6, CH3=13, CH4=19.
All outputs start OFF. No solenoid/valve is operated automatically by AI.
"""
import argparse
from gpiozero import Device, OutputDevice
from gpiozero.pins.lgpio import LGPIOFactory

PINS={1:5,2:6,3:13,4:19}

def main():
    ap=argparse.ArgumentParser()
    g=ap.add_mutually_exclusive_group(required=True)
    g.add_argument('--active-low',action='store_true')
    g.add_argument('--active-high',action='store_true')
    ap.add_argument('--no-load-confirmed',action='store_true',help='confirm relay contacts have no loads connected')
    args=ap.parse_args()
    if not args.no_load_confirmed:
        print('Disconnect solenoids and all loads from relay COM/NO/NC first.')
        if input('Type NO-LOAD to continue: ').strip()!='NO-LOAD': return 1
    active_high=args.active_high
    Device.pin_factory=LGPIOFactory(chip=0)
    devices={}
    try:
        for ch,pin in PINS.items():
            devices[ch]=OutputDevice(pin,active_high=active_high,initial_value=False)
        print('Relay channels initialized OFF. Enter: 1..4 ON, 1..4 OFF, status, q')
        while True:
            cmd=input('relay> ').strip().lower()
            if cmd in ('q','quit','exit'): break
            if cmd=='status':
                print({ch:('ON' if d.value else 'OFF') for ch,d in devices.items()}); continue
            parts=cmd.split()
            if len(parts)==2 and parts[0].isdigit() and int(parts[0]) in devices and parts[1] in ('on','off'):
                ch=int(parts[0])
                if parts[1]=='on': devices[ch].on()
                else: devices[ch].off()
                print(f'CH{ch} {parts[1].upper()}')
            else:
                print('Commands: 1 on | 1 off | status | q')
    finally:
        for d in devices.values():
            d.off(); d.close()
        print('All relay GPIO outputs set to OFF.')
    return 0
if __name__=='__main__': raise SystemExit(main())
