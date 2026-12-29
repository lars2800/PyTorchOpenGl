if __name__ == "__main__":
    import torch
    import custom_backend

    a = torch.ones(3, device="custom_backend")
    b = torch.ones(3, device="custom_backend")

    c = a + b
