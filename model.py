
import x_transformers.x_transformers
from torch import nn
import torch
import torch.nn.functional as F
from token_sequence import TokenSequence
from shape_guard import shape_guard
from torch import Tensor

class EmbeddingWithNegativePadding(nn.Module):
    def __init__(self, num_embeddings, embedding_dim):
        super().__init__()
        self.embedding = nn.Embedding(num_embeddings, embedding_dim)
    
    def forward(self, input):
        input = input.clamp(min=0)
        return self.embedding(input) * (input >= 0).unsqueeze(-1)

class TokenToFeature(nn.Module):
    '''
    Embed a token into a feature vector. Entries across dimension b and l are independent.
    input: token_type, advance, pitch, velocity, duration
    output: feature
    '''
    def __init__(self, dim, n_advance, n_pitch, n_duration, n_velocity):
        super().__init__()
        self.token_type_embed = EmbeddingWithNegativePadding(3, dim)
        self.advance_embed = nn.Embedding(n_advance, dim)
        self.pitch_embed = nn.Embedding(n_pitch, dim)
        self.duration_embed = nn.Embedding(n_duration, dim)
        self.velocity_embed = nn.Embedding(n_velocity, dim)

    def forward(self, tokens: TokenSequence):
        token_type_embed = self.token_type_embed(tokens.token_type) # b l d
        advance_embed = self.advance_embed(tokens.advance) # b l d
        pitch_embed = self.pitch_embed(tokens.pitch) # b l d
        duration_embed = self.duration_embed(tokens.duration) # b l d
        velocity_embed = self.velocity_embed(tokens.velocity) # b l d
        overall_embed = token_type_embed\
            + advance_embed*tokens.is_advance.unsqueeze(-1)\
            + (pitch_embed + velocity_embed + duration_embed)*tokens.is_note.unsqueeze(-1) # b l d
        return overall_embed

class FeatureToToken(nn.Module):
    '''
    Classify the token from a feature vector. Entries across dimension b and l are independent.
    input: feature
    output: onset_delta, pitch, velocity, duration
    ''' 
    def __init__(self, dim, n_advance, n_pitch, n_duration, n_velocity):
        super().__init__()
        self.token_type_classifier = nn.Linear(dim, 3)
        self.advance_classifier = nn.Linear(dim, n_advance)
        self.pitch_classifier = nn.Linear(dim, n_pitch)
        self.duration_classifier = nn.Linear(dim, n_duration)
        self.velocity_classifier = nn.Linear(dim, n_velocity)

        # allow pitch, duration, velocity to be generated dependently
        self.pitch_embed = nn.Embedding(n_pitch, dim)
        self.duration_embed = nn.Embedding(n_duration, dim)

    def forward(self, features, gt_token_seq: TokenSequence):
        '''
        Return the logits and nll.
        features: b l d
        '''


        @shape_guard(
            logits='b l c',
            gt='b l',
        )
        def cross_entropy_with_class_dim_last(logits, gt):
            logits = logits.permute(0, 2, 1)
            return F.cross_entropy(logits, gt, reduction='none', ignore_index=TokenSequence.PAD_TOKEN)

        @shape_guard(
            logits='b l c',
            gt='b l',
            mask='b l',
        )
        def nll(logits, gt, mask: Tensor|None = None):
            if mask is not None:
                return (cross_entropy_with_class_dim_last(logits, gt) * mask).sum(dim=1).mean()
            else:
                return cross_entropy_with_class_dim_last(logits, gt).sum(dim=1).mean()

        token_type_logits = self.token_type_classifier(features)
        token_type_nll = nll(token_type_logits, gt_token_seq.token_type, ~gt_token_seq.is_pad)

        advance_logits = self.advance_classifier(features)
        advance_nll = nll(advance_logits, gt_token_seq.advance, gt_token_seq.is_advance)

        pitch_logits = self.pitch_classifier(features)
        pitch_nll = nll(pitch_logits, gt_token_seq.pitch, gt_token_seq.is_note)
        features = features + self.pitch_embed(gt_token_seq.pitch)

        duration_logits = self.duration_classifier(features)
        duration_nll = nll(duration_logits, gt_token_seq.duration, gt_token_seq.is_note)
        features = features + self.duration_embed(gt_token_seq.duration)

        velocity_logits = self.velocity_classifier(features)
        velocity_nll = nll(velocity_logits, gt_token_seq.velocity, gt_token_seq.is_note)

        return {
            'token_type_logits': token_type_logits,
            'advance_logits': advance_logits,
            'pitch_logits': pitch_logits,
            'duration_logits': duration_logits,
            'velocity_logits': velocity_logits,

            'token_type_nll': token_type_nll,
            'advance_nll': advance_nll,
            'pitch_nll': pitch_nll,
            'duration_nll': duration_nll,
            'velocity_nll': velocity_nll,
        }

    @shape_guard(
        features='d',
    )
    def sample(self, features):
        '''
        Sample a token from the features.
        '''

        def sample_from_logits(logits):
            return torch.multinomial(F.softmax(logits, dim=0), 1).squeeze(0)
        
        token_type = sample_from_logits(self.token_type_classifier(features))
        if token_type == TokenSequence.BAR_TOKEN:
            return {'token_type': TokenSequence.BAR_TOKEN}
        
        elif token_type == TokenSequence.ADVANCE_TOKEN:
            advance = sample_from_logits(self.advance_classifier(features))
            return {'token_type': TokenSequence.ADVANCE_TOKEN, 'advance': advance.item()}
        
        elif token_type == TokenSequence.NOTE_TOKEN:

            pitch = sample_from_logits(self.pitch_classifier(features))
            features = features + self.pitch_embed(pitch)

            duration = sample_from_logits(self.duration_classifier(features))
            features = features + self.duration_embed(duration)

            velocity = sample_from_logits(self.velocity_classifier(features))
            return {'token_type': TokenSequence.NOTE_TOKEN, 'pitch': pitch.item(), 'duration': duration.item(), 'velocity': velocity.item()}
        else:
            raise Exception(f'Invalid token type: {token_type}')

class SkipConnection(nn.Module):
    def __init__(self, module):
        super().__init__()
        self.module = module
    
    def forward(self, x):
        return x + self.module(x)

class Encoder(nn.Module):
    '''
    Aggregate a sequence of tokens into a single feature vector.
    input: a token sequence
    output: one feature vector
    '''
    def __init__(self, dim, n_advance, n_pitch, n_duration, n_velocity, output_dim, n_layers):
        super().__init__()
        self.token_to_feature = TokenToFeature(dim=dim, n_advance=n_advance, n_pitch=n_pitch, n_duration=n_duration, n_velocity=n_velocity)
        self.transformer = x_transformers.x_transformers.AttentionLayers(
            causal=False,
            dim=dim,
            depth=n_layers,
            heads=8,
            rotary_pos_emb=True,
        )
        self.feed_forward = SkipConnection(nn.Sequential(
            nn.Linear(dim, dim),
            nn.LeakyReLU(),
            nn.Linear(dim, dim),
            nn.LeakyReLU(),
            nn.Linear(dim, dim),
        ))
        self.output_layer = nn.Linear(dim, output_dim)
        self.output_dim = output_dim

    def forward(self, input_sequences:list[TokenSequence]):
        assert isinstance(input_sequences, list)

        # concat the input sequences in length dimension
        x = torch.cat([self.token_to_feature(sequence) for sequence in input_sequences], dim=1) # b l d
        pos = torch.cat([sequence.pos for sequence in input_sequences], dim=1) # b l
        mask = torch.cat([~sequence.is_pad for sequence in input_sequences], dim=1) # b l

        x = self.transformer(x, pos=pos, mask=mask) # b l d

        # average over tokens
        denominator = mask.sum(dim=1) # b
        x = (x*mask.unsqueeze(2)).sum(dim=1) / denominator.unsqueeze(1) # b d

        # feed forward
        x = self.feed_forward(x) # b d
        x = self.output_layer(x) # b output_dim
        mean, log_var = x.chunk(2, dim=1)
        return mean, log_var

class Decoder(nn.Module):
    '''
    From a feature vector, generate a token sequence.
    input: a feature vector
    output: a token sequence
    '''
    def __init__(self, dim, n_advance, n_pitch, n_duration, n_velocity, input_dim, n_layers):
        super().__init__()
        self.token_to_feature = TokenToFeature(dim=dim, n_advance=n_advance, n_pitch=n_pitch, n_duration=n_duration, n_velocity=n_velocity)
        self.condition_input_layer = nn.Linear(input_dim, dim)
        self.transformer = x_transformers.x_transformers.AttentionLayers(
            causal=True,
            dim=dim,
            depth=n_layers,
            heads=8,
            rotary_pos_emb=True,
        )
        self.token_predictor = FeatureToToken(dim=dim, n_advance=n_advance, n_pitch=n_pitch, n_duration=n_duration, n_velocity=n_velocity)

    def forward(self, condition, target:TokenSequence):
        input_sequence = target[:, :-1]
        output_sequence = target[:, 1:]
        x = self.token_to_feature(input_sequence)
        condition = self.condition_input_layer(condition)
        x = self.transformer(x, pos=input_sequence.pos, in_attn_cond=condition)
        result = self.token_predictor(x, output_sequence)
        return result

    @shape_guard(condition="1 d")
    def sample(self, condition: torch.Tensor, duration: int):
        tokens = TokenSequence.empty(frames_per_bar=32).to(condition.device)
        condition = self.condition_input_layer(condition)
        while not (tokens.full_duration >= duration and tokens.is_bar[0,-1]):
            # predict the next token
            x = self.token_to_feature(tokens)
            x = self.transformer(x, pos=tokens.pos, in_attn_cond=condition) # b=1 l d
            x = x[0, -1, :] # d,  only use the activation of the last token
            prediction = self.token_predictor.sample(x)
            if prediction['token_type'] == TokenSequence.BAR_TOKEN:
                tokens.add_bar_token()
            elif prediction['token_type'] == TokenSequence.ADVANCE_TOKEN:
                tokens.add_advance_token(prediction['advance'])
            elif prediction['token_type'] == TokenSequence.NOTE_TOKEN:
                tokens.add_note_token(prediction['pitch'], prediction['duration'], prediction['velocity'])
            else:
                raise ValueError(f"Unknown token type: {prediction['token_type']}")
        return tokens


class VAE(nn.Module):
    def __init__(self, encoder:Encoder, decoder:Decoder):
        super().__init__()
        self.encoder = encoder
        self.decoder = decoder

    def forward(self, x:list[TokenSequence], y:TokenSequence):
        z_mean, z_log_var = self.encoder(x)
        kld = self.calculate_kld(z_mean, z_log_var)
        z = self.reparameterize(z_mean, z_log_var)
        decoder_result = self.decoder(z, y)
        return decoder_result, kld
    
    def reparameterize(self, z_mean, z_log_var):
        std = torch.exp(0.5 * z_log_var)
        eps = torch.randn_like(std)
        return z_mean + eps * std
    
    def calculate_kld(self, z_mean, z_log_var):
        return -0.5 * torch.sum(1 + z_log_var - z_mean.pow(2) - z_log_var.exp(), dim=1).mean()

if __name__ == '__main__':
    from music_data_analysis import Note, Pianoroll
    
    
    token_to_feature = TokenToFeature(dim=128, n_advance=64, n_pitch=128, n_duration=128, n_velocity=128)
    feature_to_token = FeatureToToken(dim=128, n_advance=64, n_pitch=128, n_duration=128, n_velocity=128)
    tokens = TokenSequence.tokenize(
        Pianoroll(
                notes=[
                    Note(onset=0, offset=8, pitch=60, velocity=100),
                    Note(onset=0, offset=8, pitch=64, velocity=100),
                    Note(onset=8, offset=16, pitch=60, velocity=100),
                    Note(onset=8, offset=16, pitch=64, velocity=100),
                    Note(onset=8, offset=16, pitch=65, velocity=100),
                    Note(onset=8, offset=64, pitch=70, velocity=100),
                    Note(onset=40, offset=64, pitch=20, velocity=100),
        
                ]
            )
    )
    a = token_to_feature.forward(tokens)
    b = feature_to_token.sample(a[0,0])
    print(b)