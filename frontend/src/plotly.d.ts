// plotly.js-basic-dist-min ships without types, and we only call three functions,
// so a tiny declaration beats pulling in all of @types/plotly.js.
declare module "plotly.js-basic-dist-min" {
  type Obj = Record<string, unknown>;
  const Plotly: {
    react(el: HTMLElement, data: Obj[], layout: Obj, config?: Obj): Promise<unknown>;
    purge(el: HTMLElement): void;
    Plots: { resize(el: HTMLElement): void };
  };
  export default Plotly;
}
