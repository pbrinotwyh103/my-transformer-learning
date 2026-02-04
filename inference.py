import torch
import spacy
from src.transformer import Transformer
from src.dataset import get_dataloader
import config as conf

def load_model_and_vocab():
    print("正在初始化... (需要重新加载数据集以构建完全一致的词表)")
    # 1. 重新获取词表
    # 注意：这里必须和训练时用完全一样的数据处理逻辑，否则 ID 会乱
    # 我们调用 get_dataloader 但不需要 loader，只需要 vocab
    _, _, de_vocab, en_vocab = get_dataloader(batch_size=1)
    
    # 2. 更新 Config 参数 (必须和训练时一致)
    conf.src_vocab_size = len(de_vocab)
    conf.trg_vocab_size = len(en_vocab)
    conf.src_pad_idx = de_vocab["<pad>"]
    conf.trg_pad_idx = en_vocab["<pad>"]
    conf.trg_sos_idx = en_vocab["<sos>"]
    
    print(f"词表加载完毕! DE: {len(de_vocab)}, EN: {len(en_vocab)}")

    # 3. 实例化模型架构
    model = Transformer(
        src_pad_idx=conf.src_pad_idx,
        trg_pad_idx=conf.trg_pad_idx,
        trg_sos_idx=conf.trg_sos_idx,
        enc_voc_size=conf.src_vocab_size,
        dec_voc_size=conf.trg_vocab_size,
        d_model=conf.d_model,
        n_head=conf.n_heads,
        max_len=conf.max_len,
        ffn_hidden=conf.ffn_hidden,
        n_layers=conf.n_layers,
        drop_prob=conf.drop_prob,
        device=conf.device
    ).to(conf.device)

    # 4. 加载训练好的权重
    print("正在加载模型权重 transformer_best.pt ...")
    model.load_state_dict(torch.load('transformer_best.pt', map_location=conf.device))
    model.eval() # 开启评估模式 (关闭 Dropout)
    print("模型加载成功！Ready to translate!")
    
    return model, de_vocab, en_vocab

def translate_sentence(sentence, model, de_vocab, en_vocab, device, max_len=50):
    # 1. 分词 (德语)
    spacy_de = spacy.load("de_core_news_sm")
    if isinstance(sentence, str):
        tokens = [token.text for token in spacy_de.tokenizer(sentence)]
    else:
        tokens = sentence

    # 2. 转 ID (Add <sos> and <eos>)
    # 注意：这里要处理未登录词 <unk>
    src_indexes = [de_vocab["<sos>"]] + \
                  [de_vocab[token] for token in tokens] + \
                  [de_vocab["<eos>"]]
    
    src_tensor = torch.LongTensor(src_indexes).unsqueeze(0).to(device) # [1, seq_len]
    
    # 3. 这里的逻辑是：只跑一次 Encoder，然后循环跑 Decoder
    # 但我们的 Transformer forward 封装了一起跑，所以我们简化处理：
    # 每次把当前的 trg 喂进去，取最后一个预测词
    
    trg_indexes = [en_vocab["<sos>"]]

    for i in range(max_len):
        trg_tensor = torch.LongTensor(trg_indexes).unsqueeze(0).to(device) # [1, curr_len]
        
        with torch.no_grad():
            output = model(src_tensor, trg_tensor)
        
        # output shape: [1, curr_len, vocab_size]
        # 取最后一个时间步的预测结果
        best_guess = output.argmax(2)[:, -1].item()
        
        # 如果预测到了 <eos>，结束
        if best_guess == en_vocab["<eos>"]:
            break
            
        trg_indexes.append(best_guess)

    # 4. 把 ID 转回单词
    trg_tokens = [en_vocab.itos[i] for i in trg_indexes]
    
    # 去掉开头的 <sos>
    return trg_tokens[1:]

if __name__ == "__main__":
    # Setup
    model, de_vocab, en_vocab = load_model_and_vocab()
    
    # 测试句子
    test_sentences = [
        "Ein schwarzer Hund läuft.",             # A black dog runs.
        "Zwei Männer spielen Fußball.",          # Two men playing soccer.
        "Eine Frau liest ein Buch.",             # A woman reading a book.
        "Ein kleines Mädchen isst ein Eis."      # A little girl eating ice cream.
    ]
    
    print("\n" + "="*30)
    print("🤖 开始自动测试 (Auto Testing)...")
    print("="*30)
    
    for sent in test_sentences:
        translation = translate_sentence(sent, model, de_vocab, en_vocab, conf.device)
        print(f"德语 (Src): {sent}")
        print(f"英语 (Pred): {' '.join(translation)}")
        print("-" * 20)

    print("\n" + "="*30)
    print("🎤 你的回合 (输入 'q' 退出)")
    print("="*30)
    
    while True:
        src = input("请输入一句德语: ")
        if src.lower() == 'q':
            break
            
        translation = translate_sentence(src, model, de_vocab, en_vocab, conf.device)
        print(f"> 翻译: {' '.join(translation)}\n")