namespace Supprocom.CSharp2CUDA.Functions;

/// <summary>The groups of whole blocks that have a barrier of their own.</summary>
internal enum GroupLevel
{
    Block,
    Cluster,
    Grid,
}
