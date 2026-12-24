"""USB 麦克风设备枚举与选择（只支持 USB 麦克风）。

通过 /sys/class/sound/card* 识别声卡：device 的真实路径包含 /usb 才算 USB 声卡；
采集设备取该声卡下的 pcmC*D*c，输出 ALSA 设备名 plughw:CARD=<id>,DEV=<d>，
arecord 通过 plughw 自动完成采样率/声道转换（48k 单声道 -> 16k 单声道）。
"""
import glob
import os


def _read(path, default=""):
    try:
        with open(path, "r", encoding="utf-8", errors="ignore") as f:
            return f.read().strip()
    except Exception:
        return default


def _card_usb_info(card_dir):
    """返回 (是否 USB, 产品名)。"""
    try:
        dev = os.path.realpath(os.path.join(card_dir, "device"))
    except Exception:
        dev = ""
    low = dev.lower().replace("\\", "/")
    is_usb = "/usb" in low or "/usb" in os.path.realpath(dev).lower()
    product = ""
    if is_usb:
        # device 指向 interface 目录（如 .../1-2/1-2:1.0），上一级是 USB 设备目录
        for cand in (os.path.join(dev, "..", "product"),
                     os.path.join(dev, "..", "..", "product")):
            product = _read(cand)
            if product:
                break
    return is_usb, product


def list_usb_devices():
    """枚举当前系统上的 USB 采集设备。"""
    out = []
    for card_dir in sorted(glob.glob("/sys/class/sound/card[0-9]*"),
                           key=lambda p: int(os.path.basename(p)[4:] or 0)):
        try:
            cnum = int(os.path.basename(card_dir)[4:])
        except Exception:
            continue
        is_usb, product = _card_usb_info(card_dir)
        if not is_usb:
            continue
        cid = _read(os.path.join(card_dir, "id")) or ("card%d" % cnum)
        pcm_nodes = sorted(glob.glob(os.path.join(card_dir, "pcmC%dD*c" % cnum)))
        for node in pcm_nodes:
            base = os.path.basename(node)
            # pcmC3D0c -> dev 0
            try:
                dev = int(base.split("D", 1)[1][:-1])
            except Exception:
                continue
            devstr = "plughw:CARD=%s,DEV=%d" % (cid, dev)
            label = product or ("USB 音频设备 (%s)" % cid)
            out.append({
                "card": cnum,
                "id": cid,
                "dev": dev,
                "product": product or label,
                "label": "%s（CARD=%s,DEV=%d）" % (label, cid, dev),
                "device": devstr,
                "usb": True,
            })
    return out


def resolve_device(selected=""):
    """根据已保存的选择返回可用设备；找不到时自动回退到第一个 USB 设备。"""
    devices = list_usb_devices()
    selected = (selected or "").strip()
    if selected:
        for d in devices:
            if d["device"] == selected:
                return d
        # 兼容只存了 CARD=xxx 或 card id 的情况
        for d in devices:
            if d["id"] and d["id"] in selected:
                return d
    if devices:
        return devices[0]
    return None


def device_present(devstr):
    if not devstr:
        return False
    return any(d["device"] == devstr for d in list_usb_devices())
