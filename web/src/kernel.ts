/**
 * Compiles the guard figure's kernel with FrankenThreeD's own numeric compiler, so the page runs the
 * real Wasm and the real guard. Imported by build.ts and by the test.
 */
import { compileNumericKernel as untyped } from "../../tools/ingest/numeric_kernel.mjs";

// The compiler is JavaScript; TypeScript infers its options from their defaults, which is too narrow.
const compileNumericKernel = untyped as unknown as (source: string, options: { parameterTypes: string[] }) => { wasm: Uint8Array };

export const source = "function shift(x, y, dt) { for (let i = 0; i < x.length; i++) x[i] += y[i] * dt; }";
export const parameterTypes = ["f64[]", "f64[]", "f64"];
export const compile = (): Uint8Array => compileNumericKernel(source, { parameterTypes }).wasm;
