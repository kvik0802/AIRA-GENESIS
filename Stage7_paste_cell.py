# ============================================================================
# Stage 7 paste-in cell for the existing v1.1 Kaggle notebook.
# No re-upload needed: add this as ONE new cell at the END of the notebook,
# then Run All (or run it in the same session after Parts I-VI have built the
# project tree). It writes the updated engine + autonomy/ + Stage 7 tests,
# runs tests/test_stage7.py, and runs the autonomous director demo.
# Behavior matches Part VII of AIRA_Genesis_Unified_v1.2.ipynb.
# ============================================================================
import base64
import importlib
import json
import os
import subprocess
import sys
import zlib

PROJECT_ROOT = os.getcwd()
required = ['main.py', 'core/runtime.py', 'discovery/verify.py',
            'evolution/engine.py', 'rsi/controller.py']
missing = [path for path in required
           if not os.path.exists(os.path.join(PROJECT_ROOT, path))]
if missing:
    raise SystemExit(
        'Project tree incomplete: ' + ', '.join(missing) +
        '\nRun the earlier cells of this notebook first.')

STATE_ROOT = os.environ.get('AIRA_STATE_ROOT', '')
if not STATE_ROOT:
    STATE_ROOT = os.path.join(PROJECT_ROOT, 'aira_state')
    os.makedirs(STATE_ROOT, exist_ok=True)
    print('WARNING: AIRA_STATE_ROOT not set; using ephemeral fallback:', STATE_ROOT)
os.environ['AIRA_STATE_ROOT'] = STATE_ROOT
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

# Self-contained payload: updated evolution/engine.py (optional seed_sources and
# extra_context, backward compatible) + autonomy/* + tests/test_stage7.py.
_PAYLOAD = """
eNrVfYty28ix6K8gObWXwBqiJdvrbGgzVVpbu/E5tuXI3r03JbNQEAlJWJMAQ5CWFZf//fRjHj0PkJR3k3Ou85CEec909/Rruj//
sdys26Zd3N4virqp10UxXN7+cZT8cTAYHL84O05+qpqqq7tE10uW5fRDeVUl6ds1/vjTSBe1my6Z1d20/VitbuG3VTVdt6tsCD29
b/6YJ3YoXWaHet+Y3tbXlexxVXVVuZpemw6H75v3zTuopD8kMDtstGhn1fzgspzWzRXMcrVO2ku/t3nbLofJi3VSdh+o1ftmuWo/
1rNqlVxCV21TJdWnarpZlxfzKrmCxa9KHGM5h9ZlouaybOf19DZPPpbzelauqy65aNfX+fumbGbJZTmfwwfYpmTdQptZta5WC9jc
bl1PRZc1z86OX9bzjlYH82sq2EUYruK1zdvph2qWlNNptVyXzbRKuuW8XuNSumTaNuvq0xr34WJTz9fJ5apdvG9m1ceDtpnfJtNy
sSzrqwb3cjNfdzl1Od2sVlWzVmtJcOYwZH1Zwzhvn79K5lXXtQ1OiM6nXixb2NJf4RtOEYdIlrezssFFqcIfyq56haeQJz/W1Xxm
KhrgURX1mJ36rYCzU1Wn7arS1ehEASxh/+BYK6yPxQV9j9RftTBpU4v+UrUsXKqq17dLODGE7DzpYO0X7af3tLDpvOy65ExB3XOC
sfpjlZq1ZaP3TQL/2otfuWiUdOtVMk5wl7BgUU2vSzjthSm4rFfduliu6mZaL2FSqmK3BtBZwBn4PQAEdXAQCILQqprVME7b+LUA
wmvYlnWxvl3aSRj4UrXM38UUZu/3MW0BNKi4GyVzgFAoo6NLZ9VlCcBS4Ajt6naMhRk34jMbJTiv3vpYmOl1tssRYEg7x9qwtoq/
w7iwrHLuzAr/8/zF2cmzd6dnxZuz01dv3kFJyi0Gf283sO6KAPjYorU+ruS5pgmA+pJ8DRNsOb1u265K1NoH2EmDiCP2G7B/CViA
p0IEodSo1wHUAGE5aKr1Tbv6ICBKd8e05axab1YNkgqoDf3959vT1wpWEsRGnolB7wTGWFX/2FSw9Tgf21kU4Z8kNeE50yioQAh+
cUtta0D5ZQX/B3O/AtAaQmcZ7uePxy9f/nD87L+Kt6c/nz07oZ0ewIERuZgVaklpY0B7g+d6PlHQCFOEXqF7OLHmqkqb5CA5ypPD
PDk40k10xdpWgzayVHU8LJc4xzStc6h8LznKFJSseOOgiqI4Fhv1qZ6sVu0q/aWcbyr6VXe/hEpcHxe1qq4AVqsVEYBU14Euz1QB
bZa5PZB6rgBoiQLWQE5der2Ag0DCuQRaWPFdht0B8R7oLgZJ065x3ZbsDM9OX54Uz05fvzs7fvburdiG3jrntr8J7H5Agfq7YCzx
O/CQaNe0iaYOX50ClJydvH1z+vrtSTDtWB1v1M/ugQ8MlRyMAOEQyku+NQH2LgDfDhCvxKVY4i17Cft9jdgxG+Ref4a4Yn8BXfVr
GwoLtVO3jMqPnVlYYph00+tqtgH0Rc5HTVhMEiBlEOnuCtbJ93X1sZ1viLoBgVC0qQSsv0GiT4QEqChcbEOvm8xfQfwq6FnOj4ip
RJMaPNcHw+HRI5qOnTpjGbEyTNAShf1Poisqm9tk02BVoDUXNS2nbpYbQzNhvfXuVThXFZ6cvaX8qu59BXU94uXXFzcYVD6f+OV8
WUHR58jy6m4OZ4kNH+SR4mW73Mzpkiq6+p84mUexajDldgHHY2pDxcexivP5oqDz6R0QeJXlGjieblnz7Rib25cQzNsl7hRerX6Z
uWR7YOYV0jeNwsh9IzcNeNpJ1vk2uS5XcJECs4Q0g+hAFF6mqwrG+1ivb7fBxBcm1h6hthS8aNrVAnCuA5Kj8T39iGRfU3PzGUgO
8A5ciHfpYJAN4UO9TLPhvL2pVvBzVS3nwD6mg4NBngyKgfiSqC+GOtqOFXG0jOLw1cmzvx6/fvH2lSSMqxKm6d1Qg03zoWlvGskK
fgP09puEJ5p7d56pZrdA7cA/q2JmWNBVeSNus1+U7AGoDAX2PsO1MTu/0qyI2c4Z8WzOLVYDn9IRh4H95+G9kzmLvYENh/8fMms+
2yyWqd082jKvP+IDd+2XN/nFBu6JC1yZ4J70Ia1Xt7K7Cm6mWey+VFPUIhrtHrerPiFTlZzQD0AOvHTg296TNBwDSmzVDM62w7OF
LjSDXN7O2xJnxdOL7Jaqci4uNLw+o5Cv6g6vqnUq6mfuxiMaODXt5Zd5mLFrpaYlsZpAkW4HO8bquabuOnC8m2AWznWiKIAzHfe+
yXoIg1mS298fHClqx5Q9ahtRNxB7D206b5j3fzSDvP+jXlnXblbT6JK8e9Ffk3s81MuuzXZ7DDa5A1peNTgVFo+H/KHgzlP+4Y1L
Nc4H7YfB5G77ZhkUNeyqQpxH5BqAkDAA7mT4KzBMqR6iwl66wSTz8ck9+klMJDZ1vT3FyrwsLZ/eFEpTMU6cw1BMBR3C5y9er6oQ
e0utemNoKTp/TG33WXiTmn+wtWIeFdzwMKK/aGIAcEAUsn0qAEXefaMq2NuG5UDmPlKlThJXzQ9Y7EpNXDdh5YpRNHFLe79ozdTY
/CY2bF4DR4Fypl394MdyUc9vR5o51aLpULKJg1/gjkFRHcZNkC/rNAXWU+eVQzGxbR2f0/lEsiCDU6u+QVlvARWlADBtNw1I2yBQ
r6+1gnFdVwcXwOB403nXr5/Dltf1DCTyYfK8JRwpuw8sKLPAOaOvTn/leo2IiMrDurmsqCrtM/FmvPFPWPCPSf1wyOWMuXJ/lhVy
H6VSmfKUR3YXc2f6/KVqruCUAD5msKW50yGKZ7QEo8Cclg2uEC5uvKKuUGK4TW4BoZTGyJ2Q88czRxnJSI+qxiHemZ17ri7y5QQr
xYfqthu/WwGHKLs9WbYgeOEOfdIw4nRVYfnAafIDyqi4J+t2Xc5pH2AEuOpX0R4uoHpBVVlEiPc1bVG9s1miqquvE6zjNn9ZdupI
8UKG6ySdVWtUEic39fr6uprPsmh32KTgJqbDiSHU4cjdZrEAwW4gr2dCTq2rsQtZVquDJlENgmNyydiWgYJDOx8dPT48nCgyxZXl
VRjpi4r770FRKVgW9ITLOvcuoUAWPTg4gH6uUEWi4BN7FdI0VPAbiXHPRw9xUbFeUZ+2X58TQ7qnWHnsbit/1QTOLJ4/9657gFLP
GXdoiDfhQjcaTDJPowfUiJR6VP/84OFo4mn1XFg58KECO4gc+J/teStTg7849TlYnfq+fXm/aFuG7hxJFWl7S2IqO01TK7R29C9b
NT8/+H6vdSOwYlNY4HdigT1g5xJBpTpGG5TUGiOyg3AB02aKDxzAJarc4axka6Npy608mVsbQ95jVXCJusuipg6PCljrMky5NB/k
2ijmXhLAfeRW0b/lBvC4URIBgTXh28fVUuOxLDerKnlzu75G8c3Iuu5a2KDRXiaoa/41k9f7sqxXTEaTw+TpOKmTp8mv8D+4p1+3
ykbUuUtBNSPsImmk8Wqcl4uLWZmjPHofOwJRdwMXzeo+VPxIcvkaSNLFZo2VYcgX90/DG1kIOVronV5X0w9kioDbs/p0XcJ3ONXk
n9WqPUDYYCvdlPbU7VExiYvyNjH8WFmj/ERqriQ9Gg4fZnhSjl4rSR8Oh4+z3D8PV6mVpI+Gw++htdFi2f5CtZUqc+f3tlqTMWi8
XqG2BqcI6AwcAqx7XkOfyeVmBRC+UsRIcxRwHsBjWOiZuOzs4P37RokHhGhCk4S2WLTECi2KIjHj17CXwOCgHEG/C3732LUBGAvh
QVdeSmXqBjUqN9cgrkQMufsxwVa+2CIpbGF/3J34HKMHpClX++Dou30F+/7K9W2K9d+iVGcF+iAiVBsdumudISbUnID0CNg05Uc4
B0QkqYp0GKx9leu/UbGOSnR/TXdTqme9NLpXmX4XRfo2JbpVoCv67lH3iN7Z0TkPnjsHpgHxCYg9So9sdcZ4bkBf60U1cwkHYemA
zMQp/Q7X60O4XpF80N8sGBNKc7MvlgYAXi7brko1fuYaD3MmMxLxQThzUbllayExDtY0/ITWwT4eDkDC11uL+UpIHsfl66g6kxSs
evihOsPKKh8HmtrCLV9+AsnjQ9V046MHh4eCf7H6xz41clD3fMA8a/EBpCVWm5ghI5X1DIumXLDiBGgTXnhilwdUlidaGz7IpNrW
VUTsp5a16+qn65qkW23sfqssdJf/iuWajljgxA6AmUgZ/Pp3xVXPrKrLeUUUqkdTc2dti/SmODO9Jycs9APjVDZSm+m5QDgYat0h
2A3i566yKgorY+BeoXoB7vv2ZphY1YnLuVk9hJZ4cZpa6n2itCZGlwJjLLawlqQF2Ff+fw5SLvtJbddCoHaJ6/VqIkCo/d6V/wY/
/T7SPPX1hlkHZEJ+N4XJmxUcEWmulYy1tWNPQIttwANvA/YWeFjEgbu9XBfXJGNVs5z/ROCDP5yuqIDtMbmefE5ku1Dy3jB5jiS6
udrU3TUM1VWrj6WVBJ3etNGv6ozeju4l5D80oFtudF9mVCFweBF5NxD7HcFdt5lCl9UssZj/RHkOzSt0pMD1ohyE97ByEwTcM9fP
fleLby82YwEt20V4nEvou6MHgpZFTIu+KVDsGpTvbZsLWF0LABpQkO+ws5a84MhI6XhBnI8ePAoVNALIoi4FAtaw3NwO4pyUaXAQ
tNUoE+tXQqtf4Usvn79t4VwdIAiYLWVFDZAmvtBgkWQbEit0lta3rN4lffE8gglwY97AW32LGd4RvU7Rb5eVvagXwkGOhgrJKxjv
4MBeQsYLdk8P2CfY24Oh5iO5t7/dgMyRKu6QfMQ0FGRWFGiivsQxYw+O7XkX07APh/ojD3s8X16XJx/b+UcQr9a3JEuxbH8vOTv+
CebEcjvqJ9gkoZcdG1XZAxBSWMNPYz4a8jbcqjF9IwOfzUNtbDhQvohsI3GVmbFBQX5i/y7YsGmFuhSlwEGrxRZfZ5rbd0MNgnZu
LEWwpd1cXJ5lyjAeOBS5fYcTczTtO1iQjGbzeJiUs3K5TsROkXNAO5+jPYSsIB05FaI3iHO8NBMk3FDWxKazhIPBKefa+pLQtfD6
9JeTl8Wz49fPXzw/fncCY5boLV7N0FX+Y13dGP94Mj7zdXFJ5WJNCgdYggFWtE2skE3+8dyuWsDc3zc85vMXb5/BL2d/Z2id35S3
OCapypJVVxdw9ADpcLtWszHJhJ7v+HXZXc/rC8+XXP3RdubXNchYva7jBvfLzvwu3Mfv4Gke+IQDQAKiLgB3GP79esNFtWht9ef6
+yv6HNRu4Md8bap7B5cn3q6q9sZzULdjE5wqvcKuGzzC4Yd6Pi86AEgkelz1v+DTW/qiqsOp6DIBlyUfl/2Cm/3s5fGLVygQHf/8
7vT16avTn9/auRVvXrw5efni9Ulx+vrl3+FEX714XZy8/gm//PDz859O0Ef7sXTZVc7Zt/u57BZdfdWUyOykxmorzZGFY44sNEKg
9ie3hHfkMmLQ0/ib7ontBf/ipuNvZk+wMf7UzcfKhixur1w7HaBSH+S1JsuIOSMlkJmow0BvbeIvSLYkeVAuD5gr/IbTlPW2CJ4N
MNLAi9eXVn9Rd8S8vqZ3LagiUZXk1qMqrwBqc53yr6u2XXt72XZDrKCXpmvBmBrfcHwqGCJWywG68iPLLxW3VDYJZxjjVqQLQn4P
l6BBB8SDcd/ElQd7N1yUcIvUqy7Vk4c/cKdS/AM2t/oE4kDRfmBRRXHMFSIL6uPGPMy9ZDBcL5aKoSbBpIV7MDUVYdk3AwTMaTsD
2WI82KwvD76HUwAkA/I/m0vro5Gj9E5wDV9uyhP1mEI+uoBVaK9FMTitxfPtWF/bzUc9gtx8dWwG3f5lB6A61HtPm93x1m/r2hVZ
7H5jw313Gf/NynUJU6QNxz1IuZbrAJieviWalCchfYrODhaFHSvHGr2HMI0/jO2WbutAfcBOBAYqtMfd+x1PaVZfVfSeR127w+66
fPDd49T0OqTtrFK9mdnwuvrErVIS3SdfQQPUWlDI4q4kqTG+mHch8mwKyg0/pDfD9EFeW6hLB1q5VkQ3Rqa186A34PbmAcnOhBm6
sQvJkqfJg8Dnzb0FB8CpzSt06ljftNbvhhhL5SQ401rDcP4jR7bWvMpQ/VJAg6JJm5zuPbwFOoIFX9yOTYtUaWY+wP8Pjw6Nw3Jj
nJV792TvmdmGXzPBiFyA0z06QmtMZL4wFzxRcUT/hz4ER7rr2HBniOX13KOMyRZ4PsSKtfCSDa9zAJCAa9o1stODGe4v4+SbGS42
6M8bnzAHBz7aORDbW8UIR95iDPrt052uHO1QE8F+GiBIBntXFN1skTL3nSeou8+1khx/QSG+U/ZcMiZVs+LidmzpkqCfmoUPgC+g
n1NA1aZQvaPinDxCpGtIqgvZu5B2Coomnm8/Dqi9RHrm7oyVb/EGFcuzv2bhXaI8rdLVxjzqu+DbAL5YLyrXg1U1QnsVlKlbTrts
yYoRLRSD6GAk+ucvDndsFQ6drCo/O/VnF4WS62V18dWpjY4JaIFzKtuPWcTJ0qlqvjk1F/XVKpyy+OrUJveveuZshPoU1iOXP79m
6Ad4UXYV6pLD+k6B13+57gpdwR3EKXHXWoLsWHUFUOz+DvorhSuU5raRBCvxPWyF6goyxckm5qNTf4lGObQMM5wqgwd91PYOqdcH
LhSwsUCFDpr5zZpUgfEUJnev0JRckDGGrOXTdYp/GEGpvem8N7OaTNBTXBpFq8ONxUQ+niWd2JhaqQXjFxfx9EianPhKcH3lEgDa
nsTn4GleU9zg4wSnvv4WVCZFnFOVv4TPFnHuhdamQgv6wE3M155Wi2p93Xpt1LegBTlLAREk94nObeOVBW2tb5XbTnwPx0O38GpV
fSoXy7nXzisLN4+fEIq98x2Gmeahy7lTj78EFQ32Bx27JWFDhbWIxiu3oVMSNCS7dkEXByCPgBfWdBmfJP4qaodQxy20XXOP3iIW
UKenVWXeXu7sy9R1HiX2u1KZWVpUjhlkBRujYM9pEil2moN4v2pnmym+bXAaOgWuAxMhjFKkO23cEm+cUtlq5BClY8kV1S3RGhHt
iVBFNhMqo6DWbTDj43EfrCLq4z+0x3eaWrKvvZ18cHDdv+/MwChnakmv1VNCoNhilswYg2RLl4Lr+8y99NFi9i0Y6SeAPf4GCuU/
ws1SN15t8zmCwe6rA7fdtjcJLuXo7yJSI+gGjcHtmqBctjWfs9632E515Z0QPAQXfg9uiz6PiC+BO7lwGreMv1aIepEr4CjJD09z
7Be3xJ6Q9AmLPz/4LnAAt/5I1Fithz+GF7fPFzjPtDxXilEoA+h4PArcyMl8z84dK+zXjCB2HBbrKMQErlAtZVlyHpO4zanFuVt7
cn5wNHEpay811oiF+pceTHWFCPMObCRnK56H9bCtWJ9+6WPcLZWJMeA+inq0r/fVkPNUZl/OVj0EGSmiFLfNy7cMURdPMcUIWnoo
Kf6K3AnqNijoSvD8XFwtr/JZC52MAn8iV3v77nZZbdXfqo7F+yEXqPDL+ejx4eHhxJk4cfdSdEmZ+nhGEfU1ci0puYbuJu0NKNyA
Nk1h3RoKYzAUJh2rXh0Ln9befwaUx+mf8uT7PPlznhwdZrua+WqXcXp0BA0fwP8ewv8e7ezAUU+Njx5rZe34Idvmxg+PdnWhNUVj
GBXtvu1mPYZ+CLb030ffH+7qBunIomKrc047jD0w1IgAQJvGDwjnuJLIqAlotL/czOdQeVav9f0jIydII5uvTIpqf5Wngmznq323
KMXQ4mIU6Hao36RKVwjlaBnHEd2lqsdKwrFULirGC93wx9ZeaexErAUcuxpE4xxtfWrv5FFrLBhkhDKW46/bE8+GbI9B67GRjdip
bQ/V9ZPA2iA7FK7Be6rLe7XvaiB0B4CerQuAtMmZi5r+tM7yOpgKsUZj36Nh/x6oBDrYaW7kx4mIq34Xuv8INunefQ5baZUGMWLK
swhedEJRx0LiUSiea3veyE44xqlrXsJCmR/tyDshqBuAoS8sSKCE+i6Q+jOtiOcmyA1ZcuGoPnKRrJcd3/b2CK62mPQBrSI3k8Md
9ZY7XFGslmLlYj6SDtfYV4GeWlytStR49USFUsjGZJ31ZbGZoINWwcJxTw0d3aPA152rBhbGblh98ZiatlDP2fAhSWGW6l9xA94l
BQiu4jyoq20BJe47XptD/L80Cx1IFfMtYlRsO/wIP+g8O4vKVfzSVtupXQ2k3W/JqLmlSNUjZh/dB1wIW9WexuxD78+aan3w8WgQ
hlXDOBOMIEx+fzx+9eLl3/9d+C7KV5ve2Fxs8dwW6wGfeir/ywSjQ0ZjuMVdGbVn4MyEqpVP6FzBOm5XGyLPJJ+5aOAKDnvCnufi
6/kAP4um27yE3jcGeFcKZfCy0fLfuSYYk0zeJabqU/22PZipRO+JI9mSRgBbFRQ9wka1FB1rhipzDeAC7HuJg+8G3zOfgec0WJyd
/O3nF2cnb4uT//fu5Oz18Uv48suLk//rnTtFKXEmRexBXPmhuYchaSXTTAZ91A+Ktqr4BOOlX2NBE+mcOdz1Bo93Wb6Y2uddrEcH
vv3Wo245fErNnKJ07IsY04Z620GJbMUIMZKPaL2xReyubZEqvVYijtfe0SG9LvrCc+2K0+h144XV2hZq0Gtpi8KVOyZCf+09dsIo
s+OftFOc7eB+tsehLFDpsFpGTsd7ZpujNjp896TeyCmM0M9Zva74s0d4tYvA+fbb1B8sSq8tcX/f/HbqINzWEFF2e7GFTTcN6U7x
j2FFrxoKs59+OBkpk43lH3mElLLuREzJq2Scfg1B8ggoqzS2seHq4cWYwefcxBL1T8ILtmDq+8FF/XZBAAbTMow36rcl5QsJ5fec
W+zb5Ojw8M/hXvjRG+wkIwFJ/cFMPAjTysY59etqlY766c8EpbNuPaYoZuLwssjylH4OECMW2NUocPfA1ry3/T5EiZR89nV2pK8F
MF3o8RmPQfv1d8Zvuzvueof0K+D2vV1ioWu/+AACLMGq1HzGOK5FFk0ETVEWRktapJnRrUYSak9d5UsjGkgnm1gj1wnHG8k8KFOx
+WiWKCBZ24H1h/AbW0EZjaKoQzMzPD+aZFt1ojoElpmAHpTXYbQvsZVGxpWL3Dm2Ht/ZudiI2sKJw8RGP/D3IT6sHEu09mTSeFt/
o4MXEwdHMegpKJobzJt+2nPJ9t54Kf7yo+tCwqZvLfKhS1tZNWBFopCJeW7dijQyAaWFS4I3fH7PT9UOhH1kWeY7BtOM46IP4Wkk
grzm9JQ6x7G6RfyZHDbWqWwdCWJNlM4KH1yk3hLjF4Sxz0VcDXbfKLs94Sx13dsZTqh5IpvLEIQ7HF1kfzuhrpso1woHI4VUTe8H
dwhPXCkiOGFM5Q+uPvegP078XupabSoWPNAdxQCm9lDse9baa6CPYQ/ESdZ5ICqEkqYhC3sx8mpWUlQHrCbTkN19l8gosrSFy490
ET1AUy88w9+CrFrm3On708PHbBdOJZIb0I/VET6LsSv6d0XtryUiVhhNv3a3PP8pkFgPQ4nVET8lbltIdlG+F4rvAMnebaHeSftu
Y/1gHNwp5wMfsrVKsmdz/Op2tQGKSKbG83dRfgQBIrrOMOmdvGHivE+vC06U52LTerliW2+ws4KaX7eb+YwM6XEmQ5vZOXSb6Dbg
MESh0WBoGpHpTAtiJ1wDziTKsijw8PS047E2Ux/Y1EJ6n+yCRgG87VCB9KtBTOiAsXo2PqTVamyMwFiwG4I1SbZoNnrsydZxQnpN
hBgVOq/ibnmv0CPLjjkz9FCVuI0C3wDZeAL+iIPIXgrkibjcR+obfJK1z/VCJ1HmxkU57fUmO8h623kA6jTug3OvNxnGc8eNK6v2
XLrz8qKae8Zwuud6Oajwrt46++h1tAcP1uunbE/JLZ3kW21Ynmu17SVSJdpVxM3aduIURptLd2i3rS3Zdo8Gmxy7nLJd96eNMsE0
x0ci6xW/Da60d/z/JpByvAsDRI42mbYcB7O9vEQVQLJe1RihBq2mTxJteVPRUazHVRw2pGu8BAv+Hh2f/IOBFRv4YVLwNjFkj1gZ
2MhFqcJERo21tlc/zguHeDGrWa7qdnWASU7JPy2UAwXIRSiNZWliZGhvNi4IdjLItgj35wMXLLewYW5FO1sPrmP8jbjtQvixN57Z
2X72sdd6i5NG10LJ84moW57tMwz79vnuYqoINxhPZRZ61nhfYqAbfwgQ+RprLF4t6F/zvontI3lFHgxGnXGxXpR23FFWj+mjd7o4
76s3sE7X8YiJkWcLDPc7xW8iNyEM+dT6tpCR/O4OcKL1SAD31+yXpEVfI1vtpRIR881cvFSb+TVIp806cZT7aqvN11tsfpu15i6W
mq+3y/9227wMLk1yZ7BHlNMoSgP2Na1Hsf/3VQZaqrZFJWYUc34E66+m7F9N1feg6PLNl/71q0koFnms1ldSISCQPTgqXHVGyddp
ZKPAyUrsUXI3tVhUKWnUqaOv0jxtYUnFbSJZqN2dfAkdRwVfpL3ttNSrXscE9Xo9WCfJPX4S4Nl+PcuqExYCFT2HdzEoxR1tkXU7
FI4osAF3bR5O3DTTj45jTdUKMOV16DEZdcel2JLa101RpKTbTFFMHuvFZ3f0ofzf7KS4hdaTjlEq+mAbMarMgz3naLJhv313+mbn
RHbAwF/G5m3L3ltUPD/5pXjx6s0ZbNark9fv+ufgno7sKut7HBEZ8eTN6bO/qrBAaqy94AOJPj1Rib5EppTvsdfSliooZZuJuDr2
gk0OkdS3mwYDuRWYaTilITO32fmAAm7TWig0pV/sBRyliuRwr/x3awRkpZft1bGLs3YLfTN95BlqxFxpn5+4yVJ2qMn2frWx0x39
jq7oez876XlyYh9qqJdlQRESc/lUV7hqe69XVZAfr5b/LjZ8Rht5O+twW2lPyIFsqz7KkVrjrhi/z2NfPEVBY5hjAnRwoyYx0OM+
q1+DV7n2SUwUnp2gEQY1MH6J+cM9j95HLRE70F53SeYnjrHPavqonZOhhqjBiGmBM1WPDkTS0dg4lci6x6NW9r1vi2ALVhAywBaH
V9l4y3Meu/59nwDlyaG7n7OFeDGuAhho4STreaYTSZnjxGRXSTv3jsquXPbZO9VEoVZfFf3vkuv2hh6aiEjm9zly+bQEEQD2Du2K
HQWhxjxR7xvmpSmGOkgwlwfAGhmNZdKB1EAhsteYJlXlC1u3m+m1iCX+vjGZT++U7zQJcpy+b/DpzGX9iZObUsDvkoMq09NhTlpM
OaX1ytcrzOe0bk02NspWwkHrvYR+9C7HLlcFstcR3h396GZxAYO2l3IfvTxv2NbP9MY8b72uRAm63aqmKhMctgzzvyVOhHnooFXp
UTkxHDayqeGExVLlVOLHz1z64QBTGvJed3M4MTHjSC45u1o1dybaXVKbzGuYZ0l3Eo057ofXHmrKP7swIbLLpm1QOV9wZPL3zZvT
ly+e/b04O37908lbq0Myvt5wvRzlyUONi4FPN5Q/zJPHpjz03IYaj/Lke1PDuk4HfUdcsUUdwN4Xr98VP744efn8rfFLdBaQmQU9
P/nx+OeX7+JLetC/mkfbFvI4toYH26f/gGf+8vTZf508t5NXhFDwO3mEt8l9BiY3cQhzxbKI0Ql/B7nPbeWSP4PqmYxizil29oth
HrxOUrm9bfiBX9TrfaIVMMBiKRIsafr5RFERHe7U5mxmGuGGIGASE0oF5vmUDkCjQgeLlCxaoPSzsrC5X6584E3RRPWE2ausIjry
Ds8ZpAeaLAkK/BtgqnvIMCFTwt2KBK+cmnrbnPyHS/4My1vO2kMpGGRaCXETcMB3/q6jbG/Q5+Cz/7T8Vp3pIHeekH+xbwVpLXmS
ztubPLmur64pS6mDfkMMqNOlWZiThy9aZABUNx6a8m5Kp2s3ggq5EyB4Ku2Em+Ft73gpPadfN5yqkUfAxX7TmXC7asI4ohgStlHN
GWa0KD+RDzlsDSYMqhv6i/Yo50699PTQWmTvY33Ih8pHKFXZi27teEQKap72oWfmh8HmHrxg2A9kiJhtehmZyolSg4jklTq5uaqK
+QTnbY2ZaHQiJ/oC7LNIHqpy1Ix76YtVGnC34kBV48hbI3Us7tk70BppdB44CG4ZAN2vIjOJvF3aZy6RZltmExukZz7iqRLOA4Bz
6zxE9fOj3vFlp/fMuJ6ucfvh7JpIeDhHdzice3c6nF1ziR3O0Z0O595eh7MLSOThHO51OD1AEX31ttepxBpuO5noQHY3FI0LEwJz
BxlLbIanva+eUgqRLUwYZWpjpETFBGteHIm7fYCZpCzwPcpIXHlFMViRWZ6TrgIu01Q4+4EsAwz6T217BYM8r6rlK7xDuwSJK1PF
b81w+BwO7VGc4UGxnjlz9x3mPRHMPzJLaLeCmXSmF2T3O4qzCvc4CwUkt99TX2duH/ckG6WeTnBfL1++Uom9SoyL0CVvT47Pnv31
/tnJm5fHz05Qz4vBjlFnRNGgbMJfXBf34YpFprN0sVnT+Bg9oe06lJJz0psuMOkvlyiHlox7srOclt20nKkNomSAwKYlm6b+x6Y6
CPJ2cWslw5nQ1HgeOh8X5gTjWmy04bRYal+FHOUeD3aHmdBSJeui7eiibT9kWrpXcKPyqmEGLxSvTaQj5JB9SXmYvPQD+YOMbxIh
KI8pXiHUuq5Wfh6pFUyrXRiRLsjjZG15uZlKb3YlveM5H3XdXCE3Azu2h8D4hr88V9uVJ+YNArArfvpW05FOoqimlhPkKoucC/t5
okKSbw9/5r6ZHBi7TSzlaySBnNU+qpSvImmdl/LVgr+bbvUngRUNKsbXo2SJDM2bW6AZzRNMaMN6FdwJ1Rnm2WACh9myS3qWBDNw
Ok7rPPk1k0nEl2W94pSpyWHyFPjd5GnyK/yvGYIMpA4GM3+26CLXrPE3N1HtBs5kdR8KP5IotgbMutgQ2ZnXi5pScsMsYdWdt8a2
nI9oQ5QSQ6XshjlhtOyEwj93lD3jkUphWt2ImQNBUA8MB67uv15QKh+K8oyi3LquDsgclA2THzgUc9LOZoD1QGVqlWZPGfM5ha7y
S3A0glPkI0WSEfaGjOfQYMz7FUmJQVZSDLPPuNPxMUMkuXl/GqlEFC6Y6gQIHBhAQLcTghc/i4i/+PddIv4OkSQuU8v+ig4Fl0U4
MERtdDNLzz2pMfCLOjs9fZecvHzx7gRknCRFRf/4my5XYUDh18xLEWaDsrfymZP4WxkLxBfHdybwF/lRXU+cqFRsi33yRzvQ3C/D
mBYHB/hi9gqD1eDm4xWVwDd/nWKrzkcPH0dCVWBHFWo0+7qZiKQw7DtlQs9WzWbBqWWdO5gD60vLpT18G7D7aw7/7uf84vXbNy/O
jt+9OH0NEDySh80nbGzMuYiO3uOzvOshtGnPoLDrxEUCgDuduNjs3oPXZ370aMuZ7+pIH33flvfmeFY3zUwwUcBwuSEZhgkmJUf1
jeJ9S+K7nC6DW+Ry07BbEKfIjLFwSUlmNZbHDVSPnH6f8j/V3ilq58yEurR7zP8GXhR3TNJG12nY4i/8L1Fzc8reUphDzOpsnPQS
66SXlBeonBI3IV04rEtsV+gzAYPZO0ufko3hFMlMrUinw0CMwvhP97gx/Pe5DpdqKkOfJqGy6MUVYCxHNuTDUyxQEAIOY0opz8mx
aDS9btuuKkxZqi4ciQ4uF2SnYRMdUtSQZTW1Ojj6y+WQUlIcmxwIihkc/nD87tlfT86Kn05enwDhQEeS05/PnmEaT3Q/z4MOANiq
lXqww10A0Tk5Q5KzoxMRkl7JFBR8DLuom3pdl3MN+4Vi7B2dIq1Ju2Zh5CWoVLAyXPWCMFTPK6+XlH/AVaV+cY+QuhW7CQR4UaAN
KMX/U8yT2deqQjd4zLblKFZ1PHbg4FlPrDKvcRfANI/n5eJiVhLRHCUpGzHwj3OmnpOMCfK5NNxPZIYyfQvxEGJfoHfkRmgH3JWT
cpF75Q+Dietohk3R0QVW5b+ZBjCrm00l38BD/+VslkIjVyMaiatuFZ7nI1RvPOCcn7yXmVA5hsGRnHBInPvKjxptoxxtDSKtYh09
eJSbmEYwDz9s0aPe9mGgoscq/DOGk45FF3rQ25eNJfTQiQetIwNResy+xk5YIN6BPtFIBYNuja0XoDEUjew9ZeVGbaW2KlovWDBF
V3C+odSiw0xSvhxTlHL44Aj4yg7c8IKeGQcbhEYcq8q3qn5OZGdmpY046oOy5DhPjUMrQ1NgH2xliOQL+m1Wh56pooof5Tm2Qqix
jAGC1u899A3SE2GCTtpq5yy8iMu4tL3SJ4p5xjzQfVRl7QiLXK5+5ElyBYepFtIT2sblPiPpJ3Vn8QyUck+D9JMGFmIZKNEfkyOC
P00eb+03TE/4OKE44CLBfMfsSiazCipvhafJER6L/vMvyaOto+l6ejhAlqPh8JHo2Hd62LUvfn2xkAeiW+vc8DQ53NqhrSm6Ohxk
rn8nexrpQDvkZcJUTtpx+Yvr2zi7gL893ZPjgUSuieOBeKdpCKj6qe+f5oruRNSnDc/oR2qCuItY6E0kS+ry3OD9hF1Clz7hsoRt
So+zpfskx+rVIXqh1cE3s+GQ1Qkpj4lKfDU8Omu6mY92B/CVqc2ate3T9ZxSGc0I7R2On8ghJwfzrc0L4MMW5Pli2fGC4FupcUBg
Qy0m4lgDMmViYkFd3PqvPgf/rFbtAUIA6qumNaYOs1uQZ9FMgDhhxaEW7Qx1i5XzyMsNhkJ+IsCV/mNDXoS5CG5pBEqllTF3Obpq
wYEpLc/5xAr6NhSuwsRMa3Q2DTmpddbF3iRftJ90kkX7xaZStN9UPj7BMtLlbhx/+LsG0EtMHoD5CLXaOFV5WxRR0QqcgtNvqtWT
wLg756YO34f8VbWUN1cDhL2d4tNivXKf25T64NTBx88DL8fMF+fuhOXXhJuzC0pEBM1dfpKkNlWrP2qF4i91zVz5RoahgezZAaVi
eh7vitmqaDfmiQoGydNq9aE+kkLI+bpiGtNOeCEw/JCRmf+0Dw8ZRJkb3izkvN1eHVRwiGK83vhzEJLIObng4HzjHuqRzBK13JIb
GiDLTFyhIIAn+27Kutq/c6KheqyBWz+ujMOyAP1xDxqMBUa4jTXwjy0WaK2UnJvRVE0YS8aEKi5PRoc0CiPIMNjdG8tnMQrY3APO
LYRp1P+P5ESBF7tqavowTFCZUk/pawdcFvpfKvPY4f2jJ47JTnfFdckFc4m2LGDZ0GynGZNhoPBU2Xw12Cqx2VWBOloHL1A4NscH
6a7GYRQLM+u/WgpaW3VDX3s0Xh8ZEc8zfUfeQZmGShl6kDzI4GJS7UMsLOC/nMbFocRxFNegyzt4mIcpGj5rWXykNvYLvepXChHf
jfnzl9x/HaYfqEQZee/Jj3O5mIR+zKPI93O59pNEnoKXsEsf7L2j5QXrSGS6b6YRX9wFhGsd9UQIhsv6nKcz6clGKJw2zYbaabCa
xZ1MtjO2h9wYPfX/SJ6Rkfeg2yyBswKUZKxKKZ4+Z0YlFaxyJbf5BoQiOBOohphDubalcB/aEkK5GBvuKxc7fWMqv1okd4/IxcZy
gWpPHGhPI4WaZWCk6tEkWcDpGSoagliMp4k2NjdNTTjiIEGhwXgSAUwDBfGIYL8/AXBuJKYDguP6/wKl5RJ2Nt2K+OaJNhQ7vJ/D
R8qnP3GOcrvK+ktmHvvdXNeAj/YWfqpFfoQDw6mbr98m3yf3kodS+DWV3Asc73/kf1VpBMZSqoK3UAymLEPiVr1/31xgzjtaOuiK
nE2MqGxL/wNNWI6rT5K2S85I8CRZtNMPiApzzFvxt5uqybC6989/eGwyuDlZb6zg/5fkUEUuhKl/Iwrgxj4cheZYddzobupwd4Sk
usSPciPNq9SenZ8cZWvMWI2SQEQvG4He6tN0vplBj7MxztK+IndfSWWxiPIYNDDu+RKOQxoCNpL7LjC4g9GZSc1uzPYUUGtXXGEP
fp3ANSwLlZ/CY1sBwFDBaZXaQAP/JKsRrzQSttGKxC7GhFMS9i/rAGg/el7eEjy5i3NPjpmQFtSSjFGcWPH1KAb/q/l1W+w/o/tk
NbkCAbpEjSVX2H2NmT/uS+F7hjjOANt9BHKbDzp28ZA1mDNwJGPj8zUE4kFqWxtngZzCe7bIzjB3M+3G8gv0HZKZx9cehOgi86Po
k/L9hH6Q8Ri9zaeRgZSiZQvbqJ5QVkt6qQi4GF6Y/o3IClAKudKXdUDHaWHD8TQ7Hz1El4Rk4D6NNFfTlzDCV5SN+s26lzvoYO6m
i7nbju+x69sahscxAx4fH01Wg20NHQZfL8owSnueTY9AGeFKty1eRlcyFM1+nGxdv4ivZNraj1vb9kZYMh311Njaq8yN5FAMW9CX
jCSMFMMpibprTCkCINnT5ksPWfGUKrt59m38O8LWwFGp9rc9tyyEx0O4XL+nPPJQzQoBDusV1S95TIllETl6394jbOl2f3T+SkI6
2CFU9AvluxqKUOe6mVBI9sgquzrdQiN8hjzqNx/hvWP/AqFaHC89xQ5kmpGflqmdE+SHOhSfR0StKsb5FdYIf3BoHoERtbTxLu8d
NTDICY8mYS8tSlL8nNW75eM0dl/nmvhB3tHlxtsMNErz+BmZT/kskL9i4yIaqQ+HDw97EKq7hinP2eDJ3Ri/GFRfit7z5BE5yEQx
nU+s1JrxAu2lOAkWj1IzSp482EJn/Fl/t4UKeCdt3nsEZ70de/TMrSOSXYP8BnPbkoGHAcbMoSfM7JYbOrIi/Wyl+h9ckZnDYOu5
K0y1I0u4laPL75MYCxODgqPvezbN2zB62OO72PWvkldIjQZ34qbo8VPRKAW/gyEKczz3hizbtnsW8fTK2darhulDOW/x9PIpcDDc
cjeX8m2gggd0V1xX40MVkGK/8955qnazeZKDfaR+I43u40D5v0sUY//Pf60wFtdf/y6i2J5i2P4iGIZmmc/T8EZD7Ygr8TgOeXiL
Zj04iGVWxbzDzGLH6De03Ekw+5Jtw0mXtcGgwr7nbuC/mf2LYHNrKhoPYHeKq7+PqNrHQn21jBTIR7wc9JFvlzHXEyRfPUsMTaC9
stFdpJY+Y/xXCEt3Avzd9sU7yDb/DqD/H9LWOBCzr65mT7nvd5f57iLv7XqfnOwr71lX0SNpZNGfIyYWMiWvpqHvWgQHZiR+pFj9
Xo95ymD7alpEBEnS7EBZxobqKLqSIVg170HE+JVKU2wbUl9rl0zVz79Ayjs/nPQMX+x4UEGVoi8qxEb37t4MU2n27x5e4fs+5cCL
3cy4F5Id53s1sb77XpfvQxUMUfT2w+KaKtiNag7Cq1aubDMg3CK1JxLtvYgkLMajkHp5+1NJ4cLJVi1lz+aUvJ750k+oqzKoCtu3
gUknsysaxb2wrDJhqk3E6javwqSr26K5Rv0DByZCKiXDpT8yN0RnlAo6D88vChvmlJz3L4YIxq6HrzEPYiX9u+PZq0zqGNlV/SqL
7UlgIEjzRxCs1ESitybd3ij0OvIq/uiLkermFLVZcHUy2d6ok45fs5qWAwpmelE4iPbizEl+zMK0xLvnVpXrrhCe1yaPM3dA6X2d
Lt2Ev0/dUue0FxxdBPnK+DA9WX13DzreMqrjGqOi+pq/ZUUbExBglf8wKQ8yP8Kqqka/uqUA+Sr4KpTjb7JQMVgYnZ9/c6ORYoDo
7v6aUsOgy9ifVHCb9/wfHZI0oXojP5gebOKGIsto7yh+REQ4cf8SUAudVmFAXXyAW+E+BTMPvtAV+bqSoU/nbbvkSA8c3xJjytgk
P/ikgV7+qOhfddfOFeePZ4VNrgHUMDcex4BJPrbT8gIILbCbSEGfvflZRW1oWhmxgYP6IuBe4osCWAFSpVaNg03V3qgoJW1nfu1u
6Qmn+mt5i7tGcS7PTv/z5Nm7guIfjKEFHdMQtgVjJKZ9f5cXHcXRLYpLVIcUlPEZxuBSdklND/NEdp+ZuC3mrNR09CHktLG5OkJV
GcNZDCmEaAGLrVaX5bTSDV/Bzr8xAVrjMWF2xoGhEBr84PKX45cvnitnKVQUDQY2iot9dT6KPWwlN0d6Q6/4zAb9lsiz7eBIshPE
bthq0MZnNsSLUYyCUhMzGgmUR+8QbcjKt9NVvQSmUG+I6hXPjcwIqnggX08UBZomiiLF+LoYoghdNx3eGAuG6jvlt5quU13Nq6Xf
e/gPNJSjjBqinVfaSYYUlcW6/VA15iXrLbD0C+UuRN+CydAwJgNF62Swxpnd0vtjO2viKr16JEoYj1FqlVtNXdxvlGp5Xok42rYH
g2ebBl8vKG9TwGZ9Cqotx1TEZz/BQpQfPI1p3l6bFAnpt98ilK/goDsblVQ7EH3uec40QLRPSoDoC8CJAwppE2d7pA1+cFmvKLi6
eqXkBjaQFvfBsdN1B1fcbMNJ6Ev9ipPRyA0t02t5Hxw3t8mmYWknweBZNvwOtwGorNfD/idQ/Zyd57EzSiT2OxHIbSSfwcj1V7d5
g/wkU2FUXdGmL7quJzvEo+w6HKMfbVeKDD1Rd42XgB+XPRZBXXovDDZAK+i+Hbhvx7Rbw2ZJb3ssYDo0S9Wy0Ex3u4ryWQMHhDc2
8CPIa3Ak3K7gqEUFB8A1wQ50xFMVPjUIkvc5ysn8+c95bO8P8/h2Q3WPO9d7fZj3ba9po+UvjIIGiEATPjdzoWSED2M1IhEhe2pG
IzaOk+9jdZ1oisb30Bs5HvnQjO4E9FUb78T1FfSPOCPmMYZEBzsVsnQowstmgVm+5zBpVIy5m8VBh4Ky8p4p8tg2BlRUpFULLE4I
189RXPQw68tekX90dh6Uvt3DV1OIHS4w64/ideWRoTldrGZV/ftWQ/QgspxVFFb/El3OyoPAp7Qc5yRN1kxz+l1RFnRh2NeDaXjP
6XYCauwNKX7N3CX0usmOHTdZp40be2hAWKC78W6SSXwwnerJowO9e6FpoH6+S4QR7sLyUrmo6v2IoJvZGB22J0C5fbfOe0Rp3hLr
Lf2XDh68ehLbPB5YKUdGW5R8unP/AFsKPHOW9e03SoUoh08/FDfXFbmsc7R4jNFsLx/zBGAccNyAgSJxZMD7kRAzyPTdEAFjdoWq
ZMJYwWF8EU/dfOCSlgSGY2dd9EQz3pJNwJPfAOzOdqIwbLfuukREFiAN7GwEj6Ucl2bCt95sp7lyB/9uVHZWp7IOqJAecmmoPzAr
41Ap5z3xRh7pWCN5X0SS73SNiXlgj0+rOcZvGBFIIJaMDURRTXaEBtIxgP6U+y91uvFRGAvoYUQzPH6kgv48zJ1nOUHwH+jPRvk5
tO+7H9kgFT7/6QT2ORc+Aw6vHhjSDNh80cy6CzVlo20F/XgTOuM4QaY2zbmnTpu4Y1ANN/chdP8nD6BMmgHUfDDyeKyw2hoQsNL1
Ykn6NBsIn/RBY1KbDFH3HMtI5sZa47N3Ec6BEnQFMQPlLmhRyNAxAvB3WR7kFxunR0d5lru5xMbfy0htlNwLg0wpgDHZ9PCbgAfO
Hq/+fngousBVYqkMCOVtPO3KucxDpi/aSC2TbE7tokg559UM886BWCuCs3jV/YRkk2gtkZJrIjXSOyuLzOZ/MJkYTQZ6l+BprR35
SnSp7k5kx5rEt1Bml5qcm2RtE3zk5gGyzXtawc3dFai/LCQ5Shdt86G6pacrXrQ4fIpqFUaX5YdKEdr0228/3JSrK08jVQFmIXlE
69W5DkgVBKXRqMo9UAszGcdBjDuk58rUpW4gic9g4of9ca93lJ+T8nJdYQDvJaWUMXZwsfBhV60x8HBKsMaLzCORowa53IZ+VktO
Qu7RvgRhX6IQCSP3e9ADQROOIjThyKEJBvP9S8KFXQc8AD5wcpNIDXXe54cT/xbAR+cO5xGyUhh//8t/A7fzg10=
"""
_files = json.loads(zlib.decompress(
    base64.b64decode(''.join(_PAYLOAD.split()))).decode('utf-8'))
for _rel, _body in sorted(_files.items()):
    _path = os.path.join(PROJECT_ROOT, _rel)
    os.makedirs(os.path.dirname(_path), exist_ok=True)
    with open(_path, 'w', encoding='utf-8', newline='\n') as _fh:
        _fh.write(_body)
    print('wrote %-28s %6d chars' % (_rel, len(_body)))

# Reload the updated engine and drop any cached autonomy modules so the demo
# below uses the new code in this same kernel session.
from evolution import engine as _engine_mod
importlib.reload(_engine_mod)
for _name in list(sys.modules):
    if _name == 'autonomy' or _name.startswith('autonomy.'):
        del sys.modules[_name]

# 1) Stage 7 tests (fresh subprocess, same command as v1.2).
_result = subprocess.run(
    [sys.executable, '-m', 'pytest', 'tests/test_stage7.py', '-q',
     '--no-header', '-p', 'no:cacheprovider'],
    cwd=PROJECT_ROOT, capture_output=True, text=True,
)
print(_result.stdout[-8000:])
if _result.stderr.strip():
    print('stderr:', _result.stderr[-2000:])
print('pytest exit code:', _result.returncode)

# 2) Autonomous director demo (same settings as v1.2 Part VII).
from core.model_interface import MockProvider
from autonomy import loop

live_candidate = globals().get('live_provider')
USE_LIVE_AUTONOMY = bool(globals().get('RUN_LIVE_QWEN')) and live_candidate is not None
if USE_LIVE_AUTONOMY:
    autonomy_provider = live_candidate
    autonomy_budget = 10
    autonomy_epochs = 2
    autonomy_timeout = 8
else:
    autonomy_provider = globals().get('provider') or MockProvider()
    autonomy_budget = 16
    autonomy_epochs = 3
    autonomy_timeout = 6

print('AUTONOMY PROVIDER:', getattr(autonomy_provider, 'name', 'unknown'),
      '| engine budget:', autonomy_budget,
      '| epochs:', autonomy_epochs)

autonomy_run = loop.run_autonomous_discovery(
    provider=autonomy_provider,
    state_root=STATE_ROOT,
    dev_sizes=(7, 8, 9, 10),
    acceptance_sizes=(11, 12, 13, 14),
    engine_budget=autonomy_budget,
    epochs=autonomy_epochs,
    seed=31,
    patience=2,
    timeout=autonomy_timeout,
    gate_timeout=180,
    run_gate=True,
)

print('\nAUTONOMOUS DISCOVERY DIRECTOR (dev sizes %s; locked budget=%d)' % (
    autonomy_run['dev_sizes'], autonomy_run['engine_budget']))
print('  locked signature :', autonomy_run['signature'])
print('  provider         :', autonomy_run['provider_name'])
print('  epochs run       : %d / %d | stop: %s' % (
    autonomy_run['epochs_run'], autonomy_run['epochs'],
    autonomy_run['stop_reason']))
print('  dev improvements :', autonomy_run['dev_improvements'])
print('  engine evals     :', autonomy_run['total_engine_evaluations'])
for record in autonomy_run['records']:
    engine_info = record['engine']
    print('  epoch %d | mechanism=%-22s source=%-17s dev_gain=%-4s '
          'best_size=%-4s promoted=%-5s gate=%s' % (
              record['epoch'], record['director']['mechanism'],
              record['director']['source_kind'], record['dev_gain'],
              record['best_total_size'], record['promoted'],
              record['gate_status']))
    print('    policy:', json.dumps(record['policy'], sort_keys=True))
    print('    engine: budget=%s evals=%s db=%s llm_calls=%s best=%s cost=%s' % (
        engine_info.get('budget'), engine_info.get('evaluations'),
        engine_info.get('db_records'), engine_info.get('llm_calls'),
        engine_info.get('best_id'), engine_info.get('best_cost')))

best = autonomy_run.get('best') or {}
best_artifact = best.get('artifact') or {}
final_gate = autonomy_run.get('final_gate')
print('\nBEST DEV GENERATOR')
print('  program id :', autonomy_run.get('best_program_id'))
print('  cost       :', best.get('cost'))
print('  source kind:', best.get('source_kind'))
print('  source     :')
for line in (best_artifact.get('source') or '').splitlines()[:18]:
    print('    ' + line)

print('\nFINAL INDEPENDENT GATE (fresh processes; dev + locked acceptance)')
if final_gate:
    for row in final_gate.get('instances', []):
        print('  n=%-2s split=%-10s fresh_verified=%-5s size=%-3s depth=%-2s '
              'known_best=%-3s %-16s %s' % (
                  row.get('n_wires'), row.get('split'), row.get('fresh_verified'),
                  row.get('size'), row.get('depth'), row.get('known_best'),
                  row.get('novelty_status'), row.get('novelty_relation')))
    print('  status=%s | acceptance_checked=%s | reproducible=%s' % (
        final_gate.get('status'), final_gate.get('acceptance_checked'),
        final_gate.get('reproducible')))
    for reason in final_gate.get('reasons') or []:
        print('  reason:', reason)
else:
    print('  no gate result (no verified generator)')

evidence = autonomy_run.get('evidence') or {}
print('\nEVIDENCE AND HONESTY')
print('  evidence status:', evidence.get('status'),
      '| positive=%d negative=%d zero=%d p=%.4f' % (
          evidence.get('positive', 0), evidence.get('negative', 0),
          evidence.get('zero', 0), evidence.get('p_value_positive', 1.0)))
print('  requires external review:', autonomy_run['requires_external_review'])
print('  claim:', autonomy_run['claim'],
      '| rsi_established:', autonomy_run['rsi_established'])
print('  state path :', autonomy_run['state_path'])
print('  engine root:', autonomy_run['engine_root'])
print('  SDM summary:', autonomy_run['sdm_summary'])
print('\nStage 7 paste-in finished: same behavior as Part VII of v1.2.')
