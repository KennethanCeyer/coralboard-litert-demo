#!/bin/sh
# Wait briefly after cold boot for NPU and camera device nodes to finish probing
for i in 1 2 3 4 5 6 7 8 9 10; do
    if [ -e /dev/video0 ] && [ -e /dev/torq ]; then
        break
    fi
    sleep 1
done

# Keep Cortex-A55 locked at 2.0 GHz and disable CPU deep sleep so OV5647 DMA & USB never stall
for g in /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor; do
    [ -w "$g" ] && echo performance > "$g" 2>/dev/null
done
for f in /sys/devices/system/cpu/cpu*/cpuidle/state*/disable; do
    [ -w "$f" ] && echo 1 > "$f" 2>/dev/null
done

# Enable PDM microphone hardware DC-offset filter
amixer -c 0 cset numid=4 1 >/dev/null 2>&1 || true

export PYTHONPATH="/home/root/coral_demo/pylibs:/home/root/coral_demo/app"
exec python3 /home/root/coral_demo/app/main.py "$@"
