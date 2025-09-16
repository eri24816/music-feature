from typing import Sequence
from music_data_analysis import Note, Pianoroll
import torch

import tensor_op


class TokenSequence:

    PAD_TOKEN = -1
    BAR_TOKEN = 0
    ADVANCE_TOKEN = 1
    NOTE_TOKEN = 2

    '''
    Token example:
    Bar
    Note: pitch 60, velocity 100, duration 8
    Note: pitch 70, velocity 100, duration 8
    Advance 4 // advance 4 frames
    Note: pitch 60, velocity 100, duration 8
    Note: pitch 70, velocity 100, duration 8
    Advance 4 // advance 4 frames
    Note: pitch 60, velocity 100, duration 8
    Note: pitch 70, velocity 100, duration 8
    Advance 4 // advance 4 frames
    '''

    @staticmethod
    def empty(frames_per_bar: int):
        seq = TokenSequence(pitch=torch.tensor([[]], dtype=torch.long), velocity=torch.tensor([[]], dtype=torch.long), duration=torch.tensor([[]], dtype=torch.long), advance=torch.tensor([[]], dtype=torch.long), token_type=torch.tensor([[]], dtype=torch.long), frames_per_bar=frames_per_bar)
        seq.add_bar_token()
        return seq


    @staticmethod
    def tokenize(pianoroll: Pianoroll, frames_per_bar: int = 32, min_pitch: int = 21):
        tokenized_bars = []
        for bar in pianoroll.iter_over_bars_pr():
            tokenized_bars.append(TokenSequence.tokenize_bar(bar, frames_per_bar, min_pitch))
        result = TokenSequence.cat_length_dim_single(tokenized_bars)
        return result

    @staticmethod
    def tokenize_bar(bar: Pianoroll, frames_per_bar: int, max_note_duration: int = 64, min_pitch: int = 21):
        token_type = []
        pos = []
        pitch = []
        duration = []
        velocity = []
        advance = []
        
        current_pos = 0

        def add_bar_token():
            token_type.append(TokenSequence.BAR_TOKEN)
            pos.append(current_pos)
            pitch.append(0)
            duration.append(0)
            velocity.append(0)
            advance.append(0)

        def add_note_token(pitch_value, duration_value, velocity_value):
            token_type.append(TokenSequence.NOTE_TOKEN)
            pos.append(current_pos)
            pitch.append(pitch_value - min_pitch)
            duration.append(duration_value)
            velocity.append(velocity_value)
            advance.append(0)
            
        def add_advance_token(advance_value):
            token_type.append(TokenSequence.ADVANCE_TOKEN)
            pos.append(current_pos)
            pitch.append(0)
            duration.append(0)
            velocity.append(0)
            advance.append(advance_value)
        
        add_bar_token()
        
        last_note_of_pitch = {}
        notes_with_successor = []
        for note in bar.notes:
            if (
                note.pitch in last_note_of_pitch
                and last_note_of_pitch[note.pitch].offset == note.onset
            ):
                notes_with_successor.append(last_note_of_pitch[note.pitch])
            last_note_of_pitch[note.pitch] = note
        
        for note in bar.notes:
            advance_value = note.onset - current_pos
            current_pos = note.onset
            if advance_value > 0:
                add_advance_token(advance_value=advance_value)
            
            offset = note.offset
            assert offset is not None
            if note in notes_with_successor or offset == frames_per_bar:
                duration_value = 0
            else:
                duration_value = offset - note.onset
                duration_value = min(duration_value, max_note_duration)
            add_note_token(pitch_value=note.pitch, duration_value=duration_value, velocity_value=note.velocity)

        add_bar_token()

        return TokenSequence(torch.tensor([pitch]), torch.tensor([velocity]), torch.tensor([duration]), torch.tensor([advance]), torch.tensor([token_type]), frames_per_bar)

    @staticmethod
    def cat_length_dim(token_sequences: 'list[TokenSequence]'):
        '''
        Concatenate the token sequences along the length dimension, producing a token sequence with summed length.
        Return a RawTokenSequence because there may be pad tokens in the middle, making the TokenSequence invalid.
        To get a TokenSequence, use cat_length_dim_single.
        '''

        pitch = torch.cat([token_sequence.pitch for token_sequence in token_sequences], dim=1)
        velocity = torch.cat([token_sequence.velocity for token_sequence in token_sequences], dim=1)
        duration = torch.cat([token_sequence.duration for token_sequence in token_sequences], dim=1)
        advance = torch.cat([token_sequence.advance for token_sequence in token_sequences], dim=1)
        token_type = torch.cat([token_sequence.token_type for token_sequence in token_sequences], dim=1)
        pos = torch.cat([token_sequence.pos for token_sequence in token_sequences], dim=1)

        return RawTokenSequence(pitch=pitch, velocity=velocity, duration=duration, advance=advance, token_type=token_type, pos=pos)

    @staticmethod
    def cat_length_dim_single(token_sequences: 'list[TokenSequence]'):
        '''
        Concatenate the token sequences along the length dimension. All token sequences must have batch size 1 and no pad tokens.
        '''
        assert all(token_sequence.batch_size == 1 for token_sequence in token_sequences)
        assert all(token_sequence.is_pad.sum() == 0 for token_sequence in token_sequences)

        # remove "eos" tokens from all token sequences
        pitch = torch.cat([token_sequence.pitch[:,:-1] for token_sequence in token_sequences], dim=1)
        velocity = torch.cat([token_sequence.velocity[:,:-1] for token_sequence in token_sequences], dim=1)
        duration = torch.cat([token_sequence.duration[:,:-1] for token_sequence in token_sequences], dim=1)
        advance = torch.cat([token_sequence.advance[:,:-1]   for token_sequence in token_sequences], dim=1)
        token_type = torch.cat([token_sequence.token_type[:,:-1] for token_sequence in token_sequences], dim=1)
        
        result = TokenSequence(pitch=pitch, velocity=velocity, duration=duration, advance=advance, token_type=token_type, frames_per_bar=token_sequences[0].frames_per_bar)

        # add "eos" token at the end
        result.add_bar_token()
        return result

    @staticmethod
    def cat_batch_dim(token_sequences: 'list[TokenSequence]'):
        '''
        Concatenate the token sequences along the batch dimension. Pad tokens are automatically added if the token sequences have different lengths.
        '''
        pitch = tensor_op.pad_and_cat([token_sequence.pitch for token_sequence in token_sequences], pad_dim=1, cat_dim=0)
        velocity = tensor_op.pad_and_cat([token_sequence.velocity for token_sequence in token_sequences], pad_dim=1, cat_dim=0)
        duration = tensor_op.pad_and_cat([token_sequence.duration for token_sequence in token_sequences], pad_dim=1, cat_dim=0)
        advance = tensor_op.pad_and_cat([token_sequence.advance for token_sequence in token_sequences], pad_dim=1, cat_dim=0)
        token_type = tensor_op.pad_and_cat([token_sequence.token_type for token_sequence in token_sequences], pad_dim=1, cat_dim=0, pad_value=TokenSequence.PAD_TOKEN)
        return TokenSequence(pitch=pitch, velocity=velocity, duration=duration, advance=advance, token_type=token_type, frames_per_bar=token_sequences[0].frames_per_bar)

    def __init__(self, pitch: torch.Tensor, velocity: torch.Tensor, duration: torch.Tensor, advance: torch.Tensor, token_type: torch.Tensor, frames_per_bar:int, device: torch.device|str='cpu'):

        self.pitch = pitch.to(device)
        self.velocity = velocity.to(device)
        self.duration = duration.to(device)
        self.advance = advance.to(device)
        self.token_type = token_type.to(device)
        self.frames_per_bar = frames_per_bar
        self.device = device
        
    @property
    def is_note(self):
        return self.token_type == TokenSequence.NOTE_TOKEN
    
    @property
    def is_advance(self):
        return self.token_type == TokenSequence.ADVANCE_TOKEN

    @property
    def is_bar(self):
        return self.token_type == TokenSequence.BAR_TOKEN
    
    @property
    def is_pad(self):
        return self.token_type == TokenSequence.PAD_TOKEN

    @property
    def shape(self):
        return (self.pitch.shape[0], self.pitch.shape[1])

    @property
    def batch_size(self):
        return self.pitch.shape[0]

    @property
    def num_tokens(self):
        return self.pitch.shape[1]

    @property
    def full_duration(self):
        # jump to next bar line if the last token is a bar token
        result = self.pos[:, -1] + self.is_bar[:, -1] * (self.frames_per_bar - (self.pos[:, -1] % self.frames_per_bar))

        # snap to the next bar line
        result = torch.ceil(result / self.frames_per_bar).long() * self.frames_per_bar
        return result

    @property
    def pos(self):
        pos_slices = []
        pos_slices.append(torch.zeros(self.batch_size, dtype=torch.long, device=self.device))
        if self.num_tokens > 1:
            pos_slices.append(torch.zeros(self.batch_size, dtype=torch.long, device=self.device))
        for i in range(2, self.num_tokens):
            pos_increment = 0
            pos_increment += self.advance[:, i-1]
            pos_increment += self.is_bar[:, i-1] * (self.frames_per_bar - (pos_slices[-1] % self.frames_per_bar))
            pos_slices.append(pos_slices[-1] + pos_increment)
        return torch.stack(pos_slices, dim=1)

    def __len__(self):
        return self.pitch.shape[1]
    
    def __repr__(self):
        return self.to_string(15)

    def to_string(self, max_length: int = 15):
        
        if self.batch_size > 1:
            return f'TokenSequence batch size: {self.batch_size}, token count: {self.num_tokens}, full_duration: {self.full_duration} frames\n'
        result = ''
        result += f'TokenSequence batch size: {self.batch_size}, token count: {self.num_tokens}, note count: {(self.token_type[0] == TokenSequence.NOTE_TOKEN).sum()}, full_duration: {self.full_duration} frames\n'
        for name, value in [
            ('pos', self.pos[0]),
            ('token_type', self.token_type[0]),
            ('pitch', self.pitch[0]),
            ('velocity', self.velocity[0]),
            ('duration', self.duration[0]),
            ('advance', self.advance[0]),
        ]:
            result += f'{name:11}'
            for i in range(min(len(value), max_length)):
                result += f'{int(value[i]):4}'
            if len(value) > 15:
                result += '...'
            result += '\n'
        return result

    def __getitem__(self, the_slice):
        if isinstance(the_slice, slice):
            # a ranged slice of batch dimension
            return TokenSequence(
                pitch=self.pitch[the_slice],
                velocity=self.velocity[the_slice],
                duration=self.duration[the_slice],
                advance=self.advance[the_slice],
                token_type=self.token_type[the_slice],
                frames_per_bar=self.frames_per_bar,
                device=self.device,
            )
        return RawTokenSequence(
            pitch=self.pitch[the_slice],
            velocity=self.velocity[the_slice],
            duration=self.duration[the_slice],
            advance=self.advance[the_slice],
            token_type=self.token_type[the_slice],
            pos=self.pos[the_slice],
        )

    def to(self, device: torch.device|str):
        return TokenSequence(
            pitch=self.pitch.to(device),
            velocity=self.velocity.to(device),
            duration=self.duration.to(device),
            advance=self.advance.to(device),
            token_type=self.token_type.to(device),
            frames_per_bar=self.frames_per_bar,
            device=device,
        )

    def add_bar_token(self):
        self.token_type = torch.cat([self.token_type, torch.tensor([[TokenSequence.BAR_TOKEN]], dtype=torch.long, device=self.device)], dim=1)
        self.pitch = torch.cat([self.pitch, torch.tensor([[0]], dtype=torch.long, device=self.device)], dim=1)
        self.velocity = torch.cat([self.velocity, torch.tensor([[0]], dtype=torch.long, device=self.device)], dim=1)
        self.duration = torch.cat([self.duration, torch.tensor([[0]], dtype=torch.long, device=self.device)], dim=1)
        self.advance = torch.cat([self.advance, torch.tensor([[0]], dtype=torch.long, device=self.device)], dim=1)

    def add_note_token(self, pitch, duration, velocity):
        self.token_type = torch.cat([self.token_type, torch.tensor([[TokenSequence.NOTE_TOKEN]], dtype=torch.long, device=self.device)], dim=1)
        self.pitch = torch.cat([self.pitch, torch.tensor([[pitch]], dtype=torch.long, device=self.device)], dim=1)
        self.velocity = torch.cat([self.velocity, torch.tensor([[velocity]], dtype=torch.long, device=self.device)], dim=1)
        self.duration = torch.cat([self.duration, torch.tensor([[duration]], dtype=torch.long, device=self.device)], dim=1)
        self.advance = torch.cat([self.advance, torch.tensor([[0]], dtype=torch.long, device=self.device)], dim=1)

    def add_advance_token(self, advance):
        self.token_type = torch.cat([self.token_type, torch.tensor([[TokenSequence.ADVANCE_TOKEN]], dtype=torch.long, device=self.device)], dim=1)
        self.pitch = torch.cat([self.pitch, torch.tensor([[0]], dtype=torch.long, device=self.device)], dim=1)
        self.velocity = torch.cat([self.velocity, torch.tensor([[0]], dtype=torch.long, device=self.device)], dim=1)
        self.duration = torch.cat([self.duration, torch.tensor([[0]], dtype=torch.long, device=self.device)], dim=1)
        self.advance = torch.cat([self.advance, torch.tensor([[advance]], dtype=torch.long, device=self.device)], dim=1)

    def detokenize(self, min_pitch: int = 21):
        assert self.batch_size == 1, 'Detokenization is only supported for batch size 1'
        notes: list[Note] = []
        current_pos = 0
        for i in range(1,len(self)):
            if self.token_type[0,i] == TokenSequence.NOTE_TOKEN:
                notes.append(Note(onset=current_pos, offset=current_pos + int(self.duration[0,i].item()), pitch=int(self.pitch[0,i].item()) + min_pitch, velocity=int(self.velocity[0,i].item())))
            elif self.token_type[0,i] == TokenSequence.ADVANCE_TOKEN:
                current_pos += int(self.advance[0,i].item())
            elif self.token_type[0,i] == TokenSequence.BAR_TOKEN:
                current_pos = (current_pos // self.frames_per_bar + 1) * self.frames_per_bar
        return Pianoroll(notes=notes, duration=int(self.full_duration[0].item()))

if __name__ == '__main__':
    pr = Pianoroll(
        notes=[
            Note(onset=0, offset=8, pitch=60, velocity=100),
            Note(onset=0, offset=8, pitch=64, velocity=100),
            Note(onset=8, offset=16, pitch=60, velocity=100),
            Note(onset=8, offset=16, pitch=64, velocity=100),
            Note(onset=8, offset=16, pitch=65, velocity=100),
            Note(onset=8, offset=64, pitch=70, velocity=100),
            Note(onset=65, offset=75, pitch=20, velocity=100),

        ]
    )
    token_sequence = TokenSequence.tokenize(pr)
    print(token_sequence)

class RawTokenSequence:
    def __init__(self, pitch: torch.Tensor, velocity: torch.Tensor, duration: torch.Tensor, advance: torch.Tensor, token_type: torch.Tensor, pos: torch.Tensor):
        self.pitch = pitch
        self.velocity = velocity
        self.duration = duration
        self.advance = advance
        self.token_type = token_type
        self.pos = pos

    @property
    def is_note(self):
        return self.token_type == TokenSequence.NOTE_TOKEN

    @property
    def is_advance(self):
        return self.token_type == TokenSequence.ADVANCE_TOKEN

    @property
    def is_pad(self):
        return self.token_type == TokenSequence.PAD_TOKEN