import unicodedata
from tqdm import tqdm, trange
import pickle

class Tokenizer:
    def __init__(self):
        self.vocab = []
        self.merges = []
        self.target_size = 20000

        with open("data.txt", "r") as corpus:
            self.corpus = corpus.read()
    
    @staticmethod
    def clean(message):
        cleaned_message = unicodedata.normalize('NFKC', message)
        cleaned_message = cleaned_message.lower().replace('\n', ' ').strip()
        return cleaned_message

    def train(self):
        self.corpus = Tokenizer.clean(self.corpus)
        words = self.corpus.split(' ')
        
        self.freq_map = {" ".join(list(word)) : words.count(word) for word in tqdm(set(words), desc="Counting words")}
        self.vocab = set(self.corpus)

        # Step 2a
        N = abs(self.target_size - len(self.vocab))

        for _ in trange(N, desc="Merging"):
            pair_counts = {}

            for word, count in self.freq_map.items():
                segment_list = word.split(' ')

                if len(segment_list) < 2:
                    continue

                for i in range(len(segment_list)-1):
                    a = segment_list[i]
                    b = segment_list[i+1]
                    pair = a, b
                    pair_counts[pair] = pair_counts.get(pair, 0) + count
            
            if len(pair_counts) == 0:
                break
        
            # Step 2b
            a, b = max(pair_counts, key=pair_counts.get)
            new_token = str(a)+str(b)

            # Step 2c
            new_freq_map = {}
            merge_rule = f'{a} {b}'

            for word, count in self.freq_map.items():
                new_word = word.replace(merge_rule, new_token)
                new_freq_map[new_word] = count
            
            self.freq_map = new_freq_map
            self.vocab.add(new_token)
            self.merges.append((a, b))

    def _encode_word(self, word):
        current_segment = ' '.join(list(word))

        for a, b in self.merges:
            new_token = f'{a}{b}'
            merge_rule = f'{a} {b}'

            current_segment = current_segment.replace(merge_rule, new_token)
        
        return current_segment.split(' ')

    def tokenize(self, text):
        text = Tokenizer.clean(text)
        words = text.split(' ')

        all_tokens = []
        for word in words:
            all_tokens.append(self._encode_word(word))
        
        return all_tokens


if __name__ == "__main__":
    try:
        with open('tk.pkl', 'rb') as file:
            tk = pickle.load(file)
        print("Succefully loaded tokenizer")
    except Exception as e:
        print(e)
        tk = Tokenizer()
        tk.train()
    
    prompt = "Ceci est un texte aléatoire"
    tokens = tk.tokenize(prompt)
    print(tokens)

    with open('tk.pkl', 'wb+') as file:
        pickle.dump(tk, file)
