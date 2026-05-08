import torch
import torch.nn as nn


class CompositeRegressionLoss(nn.Module):
    def __init__(self, lambda_aux=0.3, lambda_l2=1e-4):
        super().__init__()
        self.lambda_aux = lambda_aux
        self.lambda_l2 = lambda_l2
        self.smooth_l1 = nn.SmoothL1Loss()

    def forward(self, outputs, target, model=None):
        main_loss = self.smooth_l1(outputs["main_pred"], target)

        text_loss = self.smooth_l1(outputs["text_pred"], target)
        image_loss = self.smooth_l1(outputs["image_pred"], target)
        num_loss = self.smooth_l1(outputs["num_pred"], target)
        aux_loss = (text_loss + image_loss + num_loss) / 3.0

        l2_loss = target.new_tensor(0.0)
        if model is not None and self.lambda_l2 > 0:
            l2_loss = torch.stack([
                param.pow(2).sum()
                for param in model.parameters()
                if param.requires_grad
            ]).sum()

        total_loss = main_loss + self.lambda_aux * aux_loss + self.lambda_l2 * l2_loss

        return {
            "total_loss": total_loss,
            "main_loss": main_loss,
            "aux_loss": aux_loss,
            "l2_loss": l2_loss
        }
