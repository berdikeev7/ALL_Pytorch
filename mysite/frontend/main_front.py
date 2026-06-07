import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import streamlit as st
from mysite.frontend.nmist_front import  check_nmist
from mysite.frontend.cifar10_front import check_cifar10
from mysite.frontend.fashionmnist_front import check_fashionmnist10



with st.sidebar:
    name = st.radio('ML models:', ['MNIST', 'CIFAR10', 'FASHIONMNIST'])


if name == 'info':
    st.title('Welcome')


elif name == 'MNIST':
    check_nmist()


elif name == 'CIFAR10':
    check_cifar10()


elif name == 'FASHIONMNIST':
    check_fashionmnist10()


