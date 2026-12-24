import torch
from tt_cases import eight_tp,root,length

config = eight_tp()
tokens = torch.load(root/"eight/tokens.pt",weights_only=True)
tokenizer = config.tokenizer.build(tokenizer_path=config.hf_assets_path)
it = iter(config.dataloader.build(dp_rank=0, dp_world_size=1, tokenizer=tokenizer,
          max_context_length=length,num_tokens_per_microbatch=length))
for i in (0,1):
    sample = next(it)
    print(type(sample), list(sample) if isinstance(sample,dict) else type(sample).__name__)
    x,y,pos = sample.input.flatten(),sample.labels.flatten(),sample.positions.flatten()
    print(i, x.shape,y.shape,pos.shape,sample.loss_token_counts)
    assert torch.equal(x,tokens[i*length:(i+1)*length])
    assert torch.equal(y,tokens[i*length+1:(i+1)*length+1])
    assert torch.equal(pos,torch.arange(length))
    assert not sample.padding_mask.any()
    print("EXACT C4",i)
