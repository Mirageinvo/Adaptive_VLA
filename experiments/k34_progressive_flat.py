"""K-34 matched query schedule with independently initialized action queries."""

import k21_tree
import k22_model
import k26_attention
import k34_model


MODE = "progressive_flat_attn24"
READOUT_QUERIES = (4, 8, 16)


def build(torch):
    from torch.utils.checkpoint import checkpoint

    Parent = k34_model.build(torch)["K34Parents"]
    tree_ops = k21_tree.build(torch)

    class ProgressiveFlat(Parent):
        hierarchical = False

        def __init__(self, *args, seed=0, matched_readout=False, **kwargs):
            rng = torch.random.get_rng_state()
            try:
                super().__init__(*args, seed=seed, **kwargs)
            finally:
                torch.random.set_rng_state(rng)
            self.mode = MODE
            self.matched_readout = matched_readout
            # Keep the K-34 backbone and readout, and remove the learned tree geometry.
            for name in ("dur", "split1", "split2", "exp1", "exp2"):
                delattr(self, name)
            generator = torch.Generator().manual_seed(seed * 100003 + 71)
            self.inserted_queries = torch.nn.ParameterList()
            for depth, width in zip(k34_model.EXITS, READOUT_QUERIES, strict=True):
                if depth != 8:
                    query = self.q0.detach()[0, :1].expand(width, -1).clone()
                    noise = torch.randn(query.shape, generator=generator, dtype=query.dtype, device="cpu")
                    query += .01 * noise.to(query.device)
                    self.inserted_queries.append(torch.nn.Parameter(query))
                boundaries = torch.linspace(0., k21_tree.T, width + 1)
                intervals = torch.stack((boundaries[:-1], boundaries[1:]), dim=-1)[None]
                self.register_buffer(f"grid_{depth}", intervals, persistent=False)

        def forward(self, batch, po, state, exit_depth=None, all_exits=False):
            chosen = getattr(self, "exit_depth", 24) if exit_depth is None else int(exit_depth)
            if chosen not in k34_model.EXITS or not getattr(self, "exits_attached", False):
                raise ValueError("Attach the K-34 heads and select L8, L16 or L24")
            stop = 24 if all_exits else chosen
            bar = self.bar
            device = batch["input_ids"].device
            with torch.no_grad():
                images = bar.vlm.get_image_features(batch["pixel_values"], batch.get("pixel_attention_mask"))
            _, _, text, _ = bar._build_vlm_inputs_embeds(
                input_ids=batch["input_ids"], inputs_embeds=None, pixel_values=None,
                pixel_attention_mask=None, image_hidden_states=images)
            batch_size, text_tokens, _ = text.shape
            bank = self._bank(batch, text) if self.router_mode == "on" else None
            state_signal = self.state_proj(self.normalize_state(state, device))[:, None]
            actions = self.q0 + self.slot + state_signal
            counters = dict(
                vision=1, text=[0] * 24, expert=[0] * 24, active=[0] * 24, router=[],
                kv=int(bank is not None), expand=0, heads=[], exit_depth="all" if all_exits else chosen)
            exits, route_info = {}, []
            for stage, (first, depth, slots) in enumerate(k22_model.STAGES):
                if stage:
                    new = self.inserted_queries[stage - 1][None] + state_signal
                    actions = torch.cat((actions, new), dim=1)
                    counters["expand"] += 1
                mask = self._mask(batch["attention_mask"], text_tokens, len(slots), device)
                positions = self._pos(batch_size, text_tokens, slots, po, device)
                cos, sin = bar.vlm.text_model.rotary_emb(
                    text[:, :1].expand(-1, text_tokens + len(slots), -1), position_ids=positions)
                for layer in range(first, depth):
                    if self.checkpoint and self.training:
                        text, actions = checkpoint(self._layer, layer, text, actions, mask, cos, sin,
                                                   use_reentrant=False)
                    else:
                        text, actions = self._layer(layer, text, actions, mask, cos, sin)
                    counters["text"][layer] = counters["expert"][layer] = 1
                    counters["active"][layer] = len(slots)
                    if bank is not None and layer in k26_attention.AFTER:
                        actions, info = self.router(actions, bank["K"], bank["V"], bank["valid"],
                                                    (len(slots),), False, collect=self.collect,
                                                    keep_maps=self.keep_maps)
                        counters["router"].append(len(slots))
                        route_info.append(info)
                grid = getattr(self, f"grid_{depth}").float().expand(batch_size, -1, -1)
                if self.matched_readout:
                    weights = (tree_ops["split_weights"](weights, previous_grid, grid[:, ::2, 1])
                               if stage else tree_ops["root_weights"](grid))
                    previous_grid = grid
                if all_exits or depth == chosen:
                    if not self.matched_readout:
                        weights = tree_ops["root_weights"](grid)
                    result = self._head(depth, actions[:, -grid.shape[1]:], grid, weights, counters)
                    result.update({("leaves" if depth == 24 else "nodes"): grid}, weights=weights)
                    exits[depth] = result
                if depth == stop:
                    break
            result = dict(exits[stop], exit_depth=counters["exit_depth"])
            if stop == 24:
                result["hv_last"] = text
            if all_exits:
                result["exits"] = exits
            if bank is not None:
                result["bank"] = dict(counts=bank["counts"], n_max=bank["E"].shape[1], dv=bank["E"].shape[2])
                if self.collect or self.keep_maps:
                    result["router"] = route_info
            self.counters = counters
            return result

    return ProgressiveFlat
