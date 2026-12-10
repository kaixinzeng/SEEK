"""Bind one repetition's process tree before exec; no algorithm source modification."""
import argparse
import os

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--cpus',required=True)
    p.add_argument('command',nargs=argparse.REMAINDER)
    args = p.parse_args()
    command = args.command[1:] if args.command[:1]==['--'] else args.command
    if not command:
        p.error('Missing command')
    selected = {int(value) for value in args.cpus.split(',')}
    if not selected or not selected <= os.sched_getaffinity(0):
        raise ValueError('CPU selection is empty or outside the Slurm allocation')
    os.sched_setaffinity(0,selected)
    os.execvpe(command[0],command,os.environ)

if __name__=='__main__':
    main()
