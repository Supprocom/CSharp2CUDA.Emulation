using System.Runtime.InteropServices;

namespace Supprocom.CSharp2CUDA.Functions;

[StructLayout(LayoutKind.Auto)]
internal readonly record struct GroupKey(GroupKind Kind, int ScopeId, int Warp, int Start, uint MaskOrSize);
