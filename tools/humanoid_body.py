"""Menyusun bagian `scene` robot humanoid untuk contoh 07 dan 08.  python tools/humanoid_body.py"""
def body(accent="#0284c7"):
    W, D, K = '"#f1f5f9", shine=0.55', '"#1e293b", shine=0.5, metal=0.5', '"#0b1120", shine=0.95'
    A = f'"{accent}", shine=0.6'
    o = []
    def a(k, n, rest, c, on=None, at=None):
        o.append(f'    {k} "{n}", {rest}' + (f', on="{on}"' if on else '') + (f', at={at}' if at else '') + f', color={c}')
    o.append('    // Trunk: every part hangs on "pelvis"')
    a('box', 'pelvis', 'size=[0.16, 0.22, 0.13], round=0.05', W, None, '[0, 0, 0.88]')
    a('capsule', 'waist', 'r=0.075, top=0.085, h=0.1', D, 'pelvis', '[0, 0, 0.12]')
    a('box', 'chest', 'size=[0.2, 0.33, 0.29], round=0.08', W, 'pelvis', '[0, 0, 0.33]')
    a('box', 'chest_panel', 'size=[0.03, 0.17, 0.1], round=0.012', K, 'pelvis', '[0.092, 0, 0.37]')
    a('box', 'chest_light', 'size=[0.012, 0.1, 0.012], round=0.005', '"#22d3ee"', 'pelvis', '[0.105, 0, 0.37]')
    a('box', 'belt', 'size=[0.165, 0.2, 0.025], round=0.012', A, 'pelvis', '[0, 0, 0.045]')
    a('box', 'backpack', 'size=[0.1, 0.23, 0.24], round=0.035', D, 'pelvis', '[-0.115, 0, 0.35]')
    a('tube', 'neck', 'r=0.04, h=0.1', D, 'pelvis', '[0, 0, 0.5]')
    a('capsule', 'head', 'r=0.078, top=0.092, h=0.075', W, 'pelvis', '[0, 0, 0.625]')
    a('box', 'visor', 'size=[0.07, 0.145, 0.085], round=0.032', K, 'pelvis', '[0.066, 0, 0.635]')
    a('ball', 'eye_l', 'r=0.011', '"#67e8f9"', 'pelvis', '[0.096, 0.033, 0.642]')
    a('ball', 'eye_r', 'r=0.011', '"#67e8f9"', 'pelvis', '[0.096, -0.033, 0.642]')
    a('tube', 'ears', 'r=0.034, h=0.2, turn=[90, 0, 0]', D, 'pelvis', '[0, 0, 0.63]')
    for s, y in (('l', 1), ('r', -1)):
        nm = 'Left' if y > 0 else 'Right'
        o.append(f'    // {nm} arm: shoulder -> elbow -> hand')
        a('ball', f'shoulder_{s}', 'r=0.06', D, 'pelvis', f'[0, {0.205*y}, 0.42]')
        a('capsule', f'shoulder_pad_{s}', 'r=0.052, top=0.058, h=0.03', A, f'shoulder_{s}', f'[0, {0.022*y}, 0.012]')
        a('capsule', f'upper_arm_{s}', 'r=0.038, top=0.047, h=0.15', W, f'shoulder_{s}', f'[0, {0.015*y}, -0.14]')
        a('ball', f'elbow_{s}', 'r=0.041', D, f'shoulder_{s}', f'[0, {0.015*y}, -0.27]')
        a('capsule', f'forearm_{s}', 'r=0.029, top=0.04, h=0.15', W, f'elbow_{s}', '[0, 0, -0.12]')
        a('box', f'hand_{s}', 'size=[0.055, 0.032, 0.075], round=0.014', D, f'elbow_{s}', '[0, 0, -0.262]')
        for i, x in enumerate((-0.018, 0.0, 0.018)):
            a('capsule', f'finger_{s}{i+1}', 'r=0.0085, h=0.045', D, f'elbow_{s}', f'[{x}, 0, -0.32]')
        a('capsule', f'thumb_{s}', 'r=0.009, h=0.035, turn=[0, -35, 0]', D, f'elbow_{s}', '[0.04, 0, -0.275]')
    for s, y in (('l', 1), ('r', -1)):
        nm = 'Left' if y > 0 else 'Right'
        o.append(f'    // {nm} leg: hip -> knee -> ankle; the foot is placed separately')
        a('ball', f'hip_{s}', 'r=0.066', D, None, f'[0, {0.1*y}, 0.88]')
        a('capsule', f'thigh_{s}', 'r=0.052, top=0.07, h=0.23', W, f'hip_{s}', '[0, 0, -0.2]')
        a('box', f'thigh_plate_{s}', 'size=[0.02, 0.05, 0.17], round=0.009, turn=[0, 4, 0]', A, f'hip_{s}', '[0.063, 0, -0.18]')
        a('ball', f'knee_{s}', 'r=0.054', D, f'hip_{s}', '[0, 0, -0.4]')
        a('box', f'knee_cap_{s}', 'size=[0.04, 0.07, 0.09], round=0.018', A, f'knee_{s}', '[0.04, 0, 0.005]')
        a('capsule', f'shin_{s}', 'r=0.037, top=0.052, h=0.24', W, f'knee_{s}', '[0, 0, -0.2]')
        a('ball', f'ankle_{s}', 'r=0.04', D, f'knee_{s}', '[0, 0, -0.4]')
        a('box', f'foot_{s}', 'size=[0.25, 0.098, 0.022], round=0.01', D, None, f'[0.04, {0.1*y}, 0.011]')
        a('box', f'shoe_{s}', 'size=[0.225, 0.088, 0.055], round=0.026', W, f'foot_{s}', '[0, 0, 0.032]')
    return '\n'.join(o)
if __name__ == "__main__": print(body())
