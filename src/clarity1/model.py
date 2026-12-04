def shuffle3d(phase):
    if phase.ndim != 5 or phase.shape[1] % 8:
        raise ValueError('Phase tensor requires N,8C,D,H,W')
    n, q, d, h, w = phase.shape
    # Channel = 8*c + 4*ad + 2*ah + aw; spatial offsets are interleaved.
    return phase.reshape(n, q//8, 2, 2, 2, d, h, w).permute(0,1,5,2,6,3,7,4).reshape(n,q//8,2*d,2*h,2*w)


def unshuffle3d(value):
    n,c,d,h,w = value.shape
    if any(v % 2 for v in (d,h,w)):
        raise ValueError('Even spatial dimensions required')
    return value.reshape(n,c,d//2,2,h//2,2,w//2,2).permute(0,1,3,5,7,2,4,6).reshape(n,8*c,d//2,h//2,w//2)
