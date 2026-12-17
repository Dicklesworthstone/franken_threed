declare module "virtual:figures" {
  /** Every module in src/figures/, by name. build.ts writes this list. */
  export const figures: Record<string, () => Promise<{ default: (root: HTMLElement) => void | Promise<void> }>>;
}
