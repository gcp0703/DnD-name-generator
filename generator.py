import glob
import os.path as osp

import numpy as np
import torch
from torch.distributions import OneHotCategorical
from torchvision.transforms import Compose

from data import Vocabulary, OneHot, Genders, Races, ToTensor
from utils import load_model


def load_training_names(data_dir):
    """Read every name from data_dir/*.txt into a lowercase set (for case-insensitive exclusion)."""
    names = set()
    for filename in glob.glob(osp.join(data_dir, '*.txt')):
        with open(filename, 'r') as f:
            for line in f:
                line = line.strip()
                if line:
                    names.add(line.lower())
    return names


class Generator:
    """Base Generator class that can load trained model and require every subclass to implement `generate` method"""
    def __init__(self, model_path, device="cpu"):
        self.model = load_model(model_path, device=device)
        self.device = device

    def generate(self, num_samples):
        raise NotImplementedError


class RNNCellGenerator(Generator):
    def __init__(self, model_path, device="cpu"):
        super().__init__(model_path, device)

        self.vocab = Vocabulary()
        self.races = Races()
        self.genders = Genders()
        self.to_tensor = ToTensor()

        self.name_transform = Compose([self.vocab, OneHot(self.vocab.size), ToTensor()])
        self.race_transform = Compose([self.races, OneHot(self.races.size), ToTensor()])
        self.gender_transform = Compose([self.genders, OneHot(self.genders.size), ToTensor()])

    def _init_random_input(self):
        """Helper function that initialize random letter, race and gender"""
        letter = np.random.choice(self.vocab.start_letters)
        race = np.random.choice(self.races.available_races)
        gender = np.random.choice(self.genders.available_genders)

        return letter, race, gender

    def _transform_input(self, letter, race, gender):
        """Helper function to transform input into tensors"""
        letter_tensor = self.name_transform(letter).to(self.device)
        race_tensor = self.race_transform(race).to(self.device)
        gender_tensor = self.gender_transform(gender).to(self.device)

        return letter_tensor, race_tensor, gender_tensor

    def generate(self, num_samples, temperature=1.0):
        with torch.no_grad():
            print("_" * 20)
            for _ in range(num_samples):
                hx, cx = self.model.init_states(batch_size=1, device=self.device)

                letter, race, gender = self._init_random_input()
                letter_t, race_t, gender_t = self._transform_input(letter, race, gender)

                input = torch.cat([letter_t, race_t, gender_t], 1)
                outputs = [letter]

                while True:
                    output, hx, cx = self.model(input, hx, cx)

                    sample = OneHotCategorical(logits=output / temperature).sample()
                    index = torch.argmax(sample)
                    char = self.vocab.idx2char[index.item()]
                    outputs.append(char)

                    input = torch.cat([sample, race_t, gender_t], 1)

                    if char == '.' or len(outputs) == 50:
                        break

                print("Start letter: {}, Race: {}, Gender: {}".format(letter, race, gender))
                print("Generated sample: {}".format(''.join(map(str, outputs))))

            print("_" * 20)


class RNNLayerGenerator(Generator):
    def __init__(self, model_path, device="cpu", max_len=50, verbose=1, data_dir="./data"):
        super().__init__(model_path, device)
        self.max_len = max_len
        self.verbose = verbose

        self.vocab = Vocabulary()
        self.races = Races()
        self.genders = Genders()
        self.to_tensor = ToTensor()

        self.name_transform = Compose([self.vocab, OneHot(self.vocab.size), ToTensor()])
        self.race_transform = Compose([self.races, OneHot(self.races.size), ToTensor()])
        self.gender_transform = Compose([self.genders, OneHot(self.genders.size), ToTensor()])

        # Names from the training set — used to auto-exclude memorized names during generation.
        self.training_names = load_training_names(data_dir)

    def _init_random_input(self):
        """Helper function that initialize random letter, race and gender"""
        letter = np.random.choice(self.vocab.start_letters)
        race = np.random.choice(self.races.available_races)
        gender = np.random.choice(self.genders.available_genders)

        return letter, race, gender

    def _transform_input(self, letter, race, gender):
        """Helper function to transform input into tensors"""
        letter_tensor = self.name_transform(letter).to(self.device)
        race_tensor = self.race_transform(race).to(self.device)
        gender_tensor = self.gender_transform(gender).to(self.device)

        return letter_tensor, race_tensor, gender_tensor

    def _expand_dims(self, *tensors):
        """Add dimension along 0-axis to tensors"""
        return [torch.unsqueeze(t, 0) for t in tensors]

    def sample(self, letter, race, gender, temperature=1.0):
        """Sample name from start letter, race and gender.

        temperature scales logits before sampling: 1.0 (default) leaves the model distribution
        unchanged, > 1.0 flattens it (more variety, more noise), < 1.0 sharpens it (less variety,
        more memorized names). T >= 2.0 starts producing unpronounceable consonant clusters.
        Best value depends on how overfit the checkpoint is — more training -> raise temperature.
        """
        with torch.no_grad():
            assert letter in self.vocab.start_letters, "Invalid letter"
            assert race in self.races.available_races, "Invalid race"
            assert gender in self.genders.available_genders, "Invalid gender"
            assert temperature > 0, "temperature must be > 0"

            # Prepare inputs
            letter_t, race_t, gender_t = self._transform_input(letter, race, gender)
            letter_t, race_t, gender_t = self._expand_dims(letter_t, race_t, gender_t)

            # Merge all input tensors
            input = torch.cat([letter_t, race_t, gender_t], 2)
            outputs = [letter]

            # Initialize hidden states
            hx, cx = self.model.init_states(batch_size=1, device=self.device)

            while True:
                output, hx, cx = self.model(input, hx, cx, lengths=torch.tensor([1]))

                sample = OneHotCategorical(logits=output / temperature).sample()
                index = torch.argmax(sample)
                char = self.vocab.get_char(index.item())

                if char == '.' or len(outputs) == self.max_len:
                    break

                outputs.append(char)
                input = torch.cat([sample, race_t, gender_t], 2)

            name = ''.join(map(str, outputs))
            return name

    def generate(self, num_samples, temperature=1.0, race=None, gender=None,
                 exclude=None, max_attempts_per_name=50):
        """Sample unique names that are not in the training set.

        race/gender: if None, randomize per sample; otherwise fix to the given value.
        exclude: optional iterable of additional names to exclude (case-insensitive).
        max_attempts_per_name: give up after this many failed retries per slot.

        Returns up to num_samples entries. May return fewer if attempts are exhausted
        (e.g., a heavily-constrained race/gender slice with low novelty headroom).
        """
        excluded = set(self.training_names)
        if exclude:
            excluded.update(n.lower() for n in exclude)

        gen_names = []
        for _ in range(num_samples):
            for _attempt in range(max_attempts_per_name):
                letter = np.random.choice(self.vocab.start_letters)
                r = race if race is not None else np.random.choice(self.races.available_races)
                g = gender if gender is not None else np.random.choice(self.genders.available_genders)

                name = self.sample(letter, r, g, temperature=temperature)
                if name.lower() not in excluded:
                    excluded.add(name.lower())
                    gen_names.append([name, r, g])
                    break
            else:
                if self.verbose:
                    print(f"Warning: gave up after {max_attempts_per_name} attempts; "
                          f"returning {len(gen_names)} of {num_samples} requested.")
                break

        return gen_names


if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser(description="Generate unique D&D character names.")
    parser.add_argument("-mp", "--model_path", default="./models/rnn_layer_epoch_300.pt")
    parser.add_argument("-n", "--num", type=int, default=10, help="Number of names to generate")
    parser.add_argument("-r", "--race", default=None,
                        choices=[None, 'human', 'elf', 'dwarf', 'halforc', 'halfling', 'tiefling', 'dragonborn'],
                        help="Restrict to a single race (default: random)")
    parser.add_argument("-g", "--gender", default=None, choices=[None, 'male', 'female'],
                        help="Restrict to a single gender (default: random)")
    parser.add_argument("-T", "--temperature", type=float, default=1.0,
                        help="Sampling temperature; >1.0 = more variety, <1.0 = more memorization")
    parser.add_argument("-d", "--device", default="mps", choices=["cpu", "cuda", "mps"])
    args = parser.parse_args()

    dnd = RNNLayerGenerator(model_path=args.model_path, device=args.device)
    print(f"Excluding {len(dnd.training_names)} training names. "
          f"Generating {args.num} unique names "
          f"(race={args.race or 'any'}, gender={args.gender or 'any'}, T={args.temperature})\n")
    for name, race, gender in dnd.generate(args.num, temperature=args.temperature,
                                            race=args.race, gender=args.gender):
        print(f"  {name:20s}  ({race}, {gender})")
