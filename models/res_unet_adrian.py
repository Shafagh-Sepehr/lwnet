# Loosely inspired on https://github.com/jvanvugt/pytorch-unet
# Improvements (conv_bridge, shortcut) added by A. Galdran (Dec. 2019)

import torch
import torch.nn as nn

def conv1x1(in_planes, out_planes, stride=1):
    return nn.Conv2d(in_planes, out_planes, kernel_size=1, stride=stride, bias=False)

class ConvBlock(torch.nn.Module):
    def __init__(self, in_c, out_c, k_sz=3, shortcut=False, pool=True):
        '''
        pool_mode can be False (no pooling) or True ('maxpool')
        '''
        super(ConvBlock, self).__init__()
        if shortcut==True: self.shortcut = nn.Sequential(conv1x1(in_c, out_c), nn.BatchNorm2d(out_c))
        else: self.shortcut=False
        pad = (k_sz - 1) // 2

        block = []
        if pool: self.pool = nn.MaxPool2d(kernel_size=2)
        else: self.pool = False

        block.append(nn.Conv2d(in_c, out_c, kernel_size=k_sz, padding=pad))
        block.append(nn.ReLU())
        block.append(nn.BatchNorm2d(out_c))

        block.append(nn.Conv2d(out_c, out_c, kernel_size=k_sz, padding=pad))
        block.append(nn.ReLU())
        block.append(nn.BatchNorm2d(out_c))

        self.block = nn.Sequential(*block)
    def forward(self, x):
        if self.pool: x = self.pool(x)
        out = self.block(x)
        if self.shortcut: return out + self.shortcut(x)
        else: return out

class UpsampleBlock(torch.nn.Module):
    def __init__(self, in_c, out_c, up_mode='transp_conv'):
        super(UpsampleBlock, self).__init__()
        block = []
        if up_mode == 'transp_conv':
            block.append(nn.ConvTranspose2d(in_c, out_c, kernel_size=2, stride=2))
        elif up_mode == 'up_conv':
            block.append(nn.Upsample(mode='bilinear', scale_factor=2, align_corners=False))
            block.append(nn.Conv2d(in_c, out_c, kernel_size=1))
        else:
            raise Exception('Upsampling mode not supported')

        self.block = nn.Sequential(*block)

    def forward(self, x):
        out = self.block(x)
        return out

class ConvBridgeBlock(torch.nn.Module):
    def __init__(self, channels, k_sz=3):
        super(ConvBridgeBlock, self).__init__()
        pad = (k_sz - 1) // 2
        block=[]

        block.append(nn.Conv2d(channels, channels, kernel_size=k_sz, padding=pad))
        block.append(nn.ReLU())
        block.append(nn.BatchNorm2d(channels))

        self.block = nn.Sequential(*block)

    def forward(self, x):
        out = self.block(x)
        return out

class UpConvBlock(torch.nn.Module):
    def __init__(self, in_c, out_c, k_sz=3, up_mode='up_conv', conv_bridge=False, shortcut=False):
        super(UpConvBlock, self).__init__()
        self.conv_bridge = conv_bridge

        self.up_layer = UpsampleBlock(in_c, out_c, up_mode=up_mode)
        self.conv_layer = ConvBlock(2 * out_c, out_c, k_sz=k_sz, shortcut=shortcut, pool=False)
        if self.conv_bridge:
            self.conv_bridge_layer = ConvBridgeBlock(out_c, k_sz=k_sz)

    def forward(self, x, skip):
        up = self.up_layer(x)
        if self.conv_bridge:
            out = torch.cat([up, self.conv_bridge_layer(skip)], dim=1)
        else:
            out = torch.cat([up, skip], dim=1)
        out = self.conv_layer(out)
        return out

class UNet(nn.Module):
    def __init__(self, in_c, n_classes, layers, k_sz=3, up_mode='transp_conv', conv_bridge=True, shortcut=True):
        super(UNet, self).__init__()
        self.n_classes = n_classes
        self.first = ConvBlock(in_c=in_c, out_c=layers[0], k_sz=k_sz,
                               shortcut=shortcut, pool=False)

        self.down_path = nn.ModuleList()
        for i in range(len(layers) - 1):
            block = ConvBlock(in_c=layers[i], out_c=layers[i + 1], k_sz=k_sz,
                              shortcut=shortcut, pool=True)
            self.down_path.append(block)

        self.up_path = nn.ModuleList()
        reversed_layers = list(reversed(layers))
        for i in range(len(layers) - 1):
            block = UpConvBlock(in_c=reversed_layers[i], out_c=reversed_layers[i + 1], k_sz=k_sz,
                                up_mode=up_mode, conv_bridge=conv_bridge, shortcut=shortcut)
            self.up_path.append(block)

        # init, shamelessly lifted from torchvision/models/resnet.py
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, (nn.BatchNorm2d, nn.GroupNorm)):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

        self.final = nn.Conv2d(layers[0], n_classes, kernel_size=1)

    def encode(self, x, bottleneck_transform=None, bottleneck_adapter=None):
        x = self.first(x)
        down_activations = []
        for down in self.down_path:
            down_activations.append(x)
            x = down(x)
        # Two opt-in modules claim the U2 encoder bottleneck.  They compose in
        # a fixed order: the Haar-DWT split/fuse transform first, then the
        # spectral-gate adapter on the reconstructed bottleneck.  Both are
        # exactly the identity when disabled and in their enabled-at-init form.
        if bottleneck_transform is not None:
            transformed = bottleneck_transform(x)
            if transformed.shape != x.shape:
                raise RuntimeError(
                    'bottleneck transform shape mismatch: {} vs {}'.format(
                        tuple(transformed.shape), tuple(x.shape)))
            x = transformed
        if bottleneck_adapter is not None:
            x = bottleneck_adapter(x)
        down_activations.reverse()
        return x, tuple(down_activations)

    def decode(self, x, down_activations, return_decoder_features=False, decoder_additions=None,
               decoder_fusions=None, decoder_fusion_inputs=None, decoder_gates=None,
               stage_fusion=None, stage_fusion_index=0, stage_fusion_input=None):
        if decoder_additions is not None and len(decoder_additions) != len(self.up_path):
            raise ValueError('decoder_additions must match the number of decoder stages')
        if decoder_fusions is not None:
            if len(decoder_fusions) != len(self.up_path):
                raise ValueError('decoder_fusions must match the number of decoder stages')
            if decoder_fusion_inputs is None or len(decoder_fusion_inputs) != len(self.up_path):
                raise ValueError('decoder_fusion_inputs must match the number of decoder stages')
        if decoder_gates is not None and len(decoder_gates) != len(self.up_path):
            raise ValueError('decoder_gates must match the number of decoder stages')

        decoder_features = []
        for i, up in enumerate(self.up_path):
            x = up(x, down_activations[i])

            if decoder_additions is not None:
                addition = decoder_additions[i]
                if addition is not None:
                    if addition.shape != x.shape:
                        raise RuntimeError(
                            'cross-stage bridge shape mismatch at decoder stage {}: {} vs {}'.format(
                                i, tuple(addition.shape), tuple(x.shape)))
                    x = x + addition       # not in-place

            if decoder_fusions is not None:
                fusion = decoder_fusions[i]
                if fusion is not None:
                    fusion_input = decoder_fusion_inputs[i]
                    if fusion_input.shape != x.shape:
                        raise RuntimeError(
                            'decoder fusion shape mismatch at decoder stage {}: {} vs {}'.format(
                                i, tuple(fusion_input.shape), tuple(x.shape)))
                    x = fusion(x, fusion_input)

            # Optional two-input fusion at one decoder stage.  It runs after
            # any cross-stage addition, so it consumes the post-A1 feature.
            # When the FDPR cross-gate fusion also targets this stage it runs
            # first, so the DSEA fusion composes on its output.
            if stage_fusion is not None and i == stage_fusion_index:
                if stage_fusion_input is None:
                    raise ValueError(
                        'stage_fusion at decoder stage {} requires stage_fusion_input'.format(i))
                if stage_fusion_input.shape[-2:] != x.shape[-2:]:
                    raise RuntimeError(
                        'stage fusion spatial mismatch at decoder stage {}: {} vs {}'.format(
                            i, tuple(stage_fusion_input.shape[-2:]), tuple(x.shape[-2:])))
                x = stage_fusion(x, stage_fusion_input)

            if decoder_gates is not None:
                gate = decoder_gates[i]
                if gate is not None:
                    x = gate(x)

            decoder_features.append(x)

        logits = self.final(x)
        if return_decoder_features:
            return logits, tuple(decoder_features)
        return logits

    def forward(self, x, return_decoder_features=False, decoder_additions=None,
                decoder_fusions=None, decoder_fusion_inputs=None, decoder_gates=None,
                bottleneck_transform=None, bottleneck_adapter=None, stage_fusion=None,
                stage_fusion_index=0, stage_fusion_input=None):
        x, skips = self.encode(x, bottleneck_transform=bottleneck_transform,
                               bottleneck_adapter=bottleneck_adapter)
        return self.decode(
            x,
            skips,
            return_decoder_features=return_decoder_features,
            decoder_additions=decoder_additions,
            decoder_fusions=decoder_fusions,
            decoder_fusion_inputs=decoder_fusion_inputs,
            decoder_gates=decoder_gates,
            stage_fusion=stage_fusion,
            stage_fusion_index=stage_fusion_index,
            stage_fusion_input=stage_fusion_input,
        )


class AuxiliarySaliencyDecoder(nn.Module):
    """Auxiliary decoder that reconstructs a 3-channel structural-saliency map.

    Branches from a U-Net encoder's bottleneck and skip features and mirrors
    the existing U-Net decoder topology. It accepts no
    cross-stage additions and uses no features from any segmentation decoder.
    Its output is ``tanh``-bounded to ``[-1, +1]`` to match the structural
    target.
    """

    def __init__(self, layers, output_channels=3, k_sz=3, up_mode='transp_conv',
                 conv_bridge=True, shortcut=True):
        super(AuxiliarySaliencyDecoder, self).__init__()
        self.up_path = nn.ModuleList()
        reversed_layers = list(reversed(layers))
        for i in range(len(layers) - 1):
            block = UpConvBlock(in_c=reversed_layers[i], out_c=reversed_layers[i + 1],
                                k_sz=k_sz, up_mode=up_mode, conv_bridge=conv_bridge,
                                shortcut=shortcut)
            self.up_path.append(block)

        self.final = nn.Conv2d(layers[0], output_channels, kernel_size=1)

        # init, shamelessly lifted from torchvision/models/resnet.py
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, (nn.BatchNorm2d, nn.GroupNorm)):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

    def forward(self, bottleneck, encoder_skips):
        x = bottleneck
        for i, up in enumerate(self.up_path):
            x = up(x, encoder_skips[i])
        x = self.final(x)
        return torch.tanh(x)


class WNet(nn.Module):
    def __init__(self, in_c, n_classes, layers, k_sz=3, up_mode='transp_conv', conv_bridge=True, shortcut=True):
        super(WNet, self).__init__()
        self.n_classes = n_classes
        self.first = ConvBlock(in_c=in_c, out_c=layers[0], k_sz=k_sz,
                               shortcut=shortcut, pool=False)

        self.down_path = nn.ModuleList()
        for i in range(len(layers) - 1):
            block = ConvBlock(in_c=layers[i], out_c=layers[i + 1], k_sz=k_sz,
                              shortcut=shortcut, pool=True)
            self.down_path.append(block)

        self.up_path = nn.ModuleList()
        reversed_layers = list(reversed(layers))
        for i in range(len(layers) - 1):
            block = UpConvBlock(in_c=reversed_layers[i], out_c=reversed_layers[i + 1], k_sz=k_sz,
                                up_mode=up_mode, conv_bridge=conv_bridge, shortcut=shortcut)
            self.up_path.append(block)

        self.final = nn.Conv2d(layers[0], n_classes, kernel_size=1)
        ############################
        self.first_2 = ConvBlock(in_c=in_c+1, out_c=layers[0], k_sz=k_sz,
                                 shortcut=shortcut, pool=False)
        self.down_path_2 = nn.ModuleList()
        for i in range(len(layers) - 1):
            block = ConvBlock(in_c=2 * layers[i], out_c=layers[i + 1], k_sz=k_sz,
                              shortcut=shortcut, pool=True)
            self.down_path_2.append(block)

        self.up_path_2 = nn.ModuleList()
        reversed_layers = list(reversed(layers))
        for i in range(len(layers) - 1):
            block = UpConvBlock(in_c=reversed_layers[i], out_c=reversed_layers[i + 1], k_sz=k_sz,
                                up_mode=up_mode, conv_bridge=conv_bridge, shortcut=shortcut)
            self.up_path_2.append(block)
        self.final_2 = nn.Conv2d(layers[0], n_classes, kernel_size=1)

        # init, shamelessly lifted from torchvision/models/resnet.py
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, (nn.BatchNorm2d, nn.GroupNorm)):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

    def forward(self, data):
        x = self.first(data)
        down_activations = []
        up_activations = []

        for i, down in enumerate(self.down_path):
            down_activations.append(x)
            x = down(x)

        down_activations.reverse()

        for i, up in enumerate(self.up_path):
            x = up(x, down_activations[i])
            up_activations.append(x)

        out1 = self.final(x)

        new_data = torch.cat([data, torch.sigmoid(out1)], dim=1)
        x = self.first_2(new_data)
        down_activations = []

        up_activations.reverse()

        for i, down in enumerate(self.down_path_2):
            down_activations.append(x)
            x = down(torch.cat([x, up_activations[i]], dim=1))

        down_activations.reverse()

        up_activations = []
        for i, up in enumerate(self.up_path_2):
            x = up(x, down_activations[i])
            up_activations.append(x)
        out2 = self.final_2(x)

        return out1, out2
