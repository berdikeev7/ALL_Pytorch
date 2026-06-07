from fastapi import FastAPI
import uvicorn
from mysite.api import (nmist, cifar10, fashionmnist)


all_model_app = FastAPI()
all_model_app.include_router(nmist.mnist_app)
all_model_app.include_router(cifar10.CIFAR10Classification_app)
all_model_app.include_router(fashionmnist.fashionmnist_app)


if __name__ == "__main__":
 uvicorn.run(all_model_app, host="127.0.0.1", port=8057)